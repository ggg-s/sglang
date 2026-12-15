from __future__ import annotations

import logging
from dataclasses import replace
from itertools import accumulate
from typing import Optional

import torch

from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
from sglang.kernels.ops.speculative.dflash import (
    compute_dflash_correct_drafts_and_bonus,
)
from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardStateSlots
from sglang.srt.layers.cp.interleave import attn_cp_interleave_gather
from sglang.srt.layers.dp_attention import get_dp_tp_group
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.moe.utils import (
    draft_model_build_scope,
    speculative_moe_a2a_backend_context,
    speculative_moe_backend_context,
)
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.model_runner_components.load_model_utils import (
    build_load_config,
)
from sglang.srt.model_executor.runner_utils.shared_read_event import make_external_event
from sglang.srt.model_loader import get_model as load_srt_model
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_memory,
    get_parallel,
    get_schedule,
    get_spec,
    get_stream,
)
from sglang.srt.sampling.sampling_pipeline import VerifyStep
from sglang.srt.sampling.verify_accept import VerifyAccept
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dflash_utils import (
    apply_dflash_simulated_acceptance,
    commit_accept,
    compute_dflash_sampling_correct_drafts_and_bonus,
    is_dflash_sampling_verify_available,
)
from sglang.srt.speculative.dfly_dcut import DFlyDCut, unpack_predictions
from sglang.srt.speculative.dfly_utils import (
    DFlyPDSeed,
    DFlyRequestState,
    dfly_topk_to_local_slots,
    dfly_topk_to_token_positions,
)
from sglang.srt.speculative.draft_worker_common import make_draft_input_v2
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite
from sglang.srt.speculative.spec_utils import (
    GrammarTree,
    commit_mamba_states_after_verify,
    record_stream_each,
    record_stream_for_v2_verify,
)
from sglang.srt.utils.device import async_h2d_stack

logger = logging.getLogger(__name__)


class DFlyWorkerV2(BaseSpecWorker):
    """DFly2 block drafting with GLM-5.3-Flash target KV and sparse indices."""

    kda_commit_done: Optional[torch.cuda.Event] = None
    _kda_commit_stream: Optional[torch.cuda.Stream] = None
    _sharded_greedy_logits = False
    _logged_sharded_greedy = False
    _dcut: Optional[DFlyDCut] = None

    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        nccl_port: int,
        target_worker: TpModelWorker,
    ) -> None:
        super().__init__()
        self.server_args = server_args
        self._target_worker = target_worker
        self._draft_worker = None
        self.model_runner = target_worker.model_runner
        self.device = self.model_runner.device
        self.block_size = int(get_spec().speculative_num_draft_tokens)

        draft_model_config = self._load_draft_model_config()
        self.dfly = None
        if get_disagg().disaggregation_mode == "prefill":
            from sglang.srt.models.glm5_next_dfly import GLM53DFlyConfig

            hf_config = draft_model_config.hf_config
            if "DFlyGlm53DraftModel" not in (hf_config.architectures or ()):
                raise ValueError("PD prefill requires a GLM-5.3-Flash DFly2 checkpoint")
            self.dfly_config = GLM53DFlyConfig.from_model(hf_config)
            self.dfly_config.validate_target(self.model_runner.model.model)
            logger.info(
                "Initialized PD prefill DFly2 seed capture from config at %s.",
                draft_model_config.model_path,
            )
        else:
            self.dfly = self._load_dfly_model(draft_model_config)
            self.dfly_config = self.dfly.dfly_config
            dcut = envs.SGLANG_DFLY_DCUT.get()
            if dcut != "0":
                self._dcut = DFlyDCut(
                    dcut, self.block_size, get_spec().speculative_dspark_sps_table_path
                )
                self.dfly.dcut = self._dcut
                logger.info("DFLY D-Cut enabled (%s), greedy verification only", dcut)
            if envs.SGLANG_OPT_DFLY_SHARDED_GREEDY_LOGITS.get():
                self._init_sharded_greedy_logits()
            if envs.SGLANG_OPT_DFLY_KDA_COMMIT_OVERLAP.get():
                self._init_kda_commit_overlap()
        if self.block_size != self.dfly_config.block_size:
            raise ValueError(
                f"DFly draft ({self.dfly_config.block_size}) and verify "
                f"({self.block_size}) block sizes disagree."
            )

        self._tp_sync = SpecTpSync(get_dp_tp_group())
        self._block_offsets = torch.arange(
            self.block_size, dtype=torch.int64, device=self.device
        )
        self._max_rows = self._max_verify_rows()
        self._topk_capture = self._alloc_topk_capture()
        self.state: Optional[DFlyRequestState] = None

    def _init_sharded_greedy_logits(self) -> None:
        lp = getattr(self.model_runner.model, "logits_processor", None)
        if (
            not isinstance(lp, LogitsProcessor)
            or not lp.do_tensor_parallel_all_gather
            or lp.use_attn_tp_group
            or lp.do_tensor_parallel_all_gather_dp_attn
            or lp.use_tp_lm_head_all_to_all
        ):
            logger.warning("DFLY sharded greedy verify requires a TP vocab gather.")
            return
        # Capture one verify graph per bucket. Resolve the shard after replay
        # so the same graph also serves batches that require full logits.
        lp.defer_verify_gather = True
        lp.defer_plain_gather = True
        self._sharded_greedy_logits = True
        logger.info("DFLY sharded greedy verify enabled")

    def _init_kda_commit_overlap(self) -> None:
        if not hasattr(self.dfly, "kda_commit_done"):
            logger.warning("DFLY KDA commit stays serial: draft has no verify fence.")
            return
        # As with DFLASH's auxiliary stream, result retirement must wait on
        # copy_done, and pages must not migrate outside that lifetime.
        if (
            get_schedule().disable_overlap_schedule
            or get_memory().enable_unified_memory
            or get_memory().enable_hierarchical_cache
        ):
            logger.warning(
                "DFLY KDA commit stays serial: overlap requires the overlap "
                "scheduler without unified memory or HiCache."
            )
            return
        done = make_external_event(torch.cuda)
        if done is None:
            logger.warning("DFLY KDA commit stays serial: no external CUDA events.")
            return
        self._kda_commit_stream = get_stream("dfly_kda_commit")
        # Initialize before warmup/capture. Every graph bucket waits on the
        # same event, which is re-recorded after each real verify commit.
        done.record(self._kda_commit_stream)
        self.kda_commit_done = self.dfly.kda_commit_done = done
        logger.info("DFLY KDA commit overlap enabled (wait after draft, before verify)")

    def _load_draft_model_config(self) -> ModelConfig:
        draft_path = get_spec().speculative_draft_model_path
        if draft_path is None:
            raise ValueError("DFLY requires --speculative-draft-model-path")

        return ModelConfig.from_server_args(
            self.server_args,
            model_path=draft_path,
            model_revision=get_spec().speculative_draft_model_revision,
            is_draft_model=True,
            context_length=self.model_runner.model_config.context_len,
        )

    def _load_dfly_model(self, draft_model_config: ModelConfig):
        target_model = self.model_runner.model
        load_config = build_load_config(
            server_args=self.server_args,
            tp_rank=get_parallel().tp_rank,
            load_format=get_spec().speculative_draft_load_format,
            remote_instance_weight_transporter_engine=None,
            remote_instance_weight_transporter_session_id="",
            draft_model_idx=0,
            weight_cache_mode="off",
            weight_cache_socket=None,
        )
        with (
            speculative_moe_backend_context(),
            speculative_moe_a2a_backend_context(),
            draft_model_build_scope(),
        ):
            dfly = load_srt_model(
                model_config=draft_model_config,
                load_config=load_config,
                device_config=DeviceConfig(self.device),
            )

        if not hasattr(dfly, "dfly_config") or not hasattr(dfly, "draft_into_verify"):
            raise ValueError(
                f"Loaded draft model {type(dfly).__name__} does not implement the "
                "DFly interface (dfly_config / draft_into_verify)."
            )

        embed_tokens = target_model.model.embed_tokens
        lm_head = target_model.lm_head
        dfly.bind_target(embed_tokens, lm_head)
        dfly.bind_target_cache(target_model.model)
        target_model.dfly = dfly
        logger.info(
            "Loaded standalone DFly2 draft %s from %s (layers=%d, block_size=%d, "
            "target_kv_layers=%s, target_index_layers=%s).",
            type(dfly).__name__,
            draft_model_config.model_path,
            dfly.dfly_config.num_layers,
            dfly.dfly_config.block_size,
            dfly.dfly_config.target_kv_layers,
            dfly.dfly_config.target_index_layers,
        )
        return dfly

    def _max_verify_rows(self) -> int:
        graph = get_exec().graph.cuda_graph_config
        graph_bs = graph.decode.max_bs if graph is not None else None
        max_bs = max(graph_bs or 0, get_schedule().max_running_requests or 0, 1)
        return max_bs * self.block_size

    def _alloc_topk_capture(self) -> torch.Tensor:
        config = self.dfly_config
        capture = torch.full(
            (config.num_layers, self._max_rows, config.target_index_topk),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        model = self.model_runner.model.model
        for i, layer_id in enumerate(config.target_index_layers):
            model.layers[layer_id].self_attn.indexer.dfly_topk_capture = capture[i]
        return capture

    def alloc_memory_pool(
        self,
        memory_pool_config=None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
    ) -> None:
        super().alloc_memory_pool(
            memory_pool_config=memory_pool_config,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
        )
        if self.dfly is None:
            # PD prefill uses the target's top-k capture to export a seed.
            return
        config = self.dfly_config
        self.state = DFlyRequestState(
            pool_size=req_to_token_pool.req_to_token.shape[0],
            hidden_size=self.model_runner.model_config.hidden_size,
            num_layers=config.num_layers,
            target_topk=config.target_index_topk,
            dtype=self.model_runner.dtype,
            device=self.device,
        )
        self.dfly.bind_buffers(
            state=self.state,
            candidates_out=torch.zeros(
                self._max_rows, dtype=torch.int64, device=self.device
            ),
        )

    @property
    def spec_v2_attn_backends(self) -> tuple:
        return (self._target_worker.model_runner.attn_backend,)

    def init_attention_backends(self) -> None:
        backend = self.model_runner.attn_backend
        if not isinstance(backend, HybridLinearAttnBackend):
            raise ValueError("GLM-5.3 DFly2 requires hybrid attention")
        sparse = backend.full_attn_backend
        if (
            not isinstance(sparse, DeepseekSparseAttnBackend)
            or sparse.qk_rope_head_dim != 0
            or sparse.attn_dcp_size != 1
            or sparse.hisparse_coordinator is not None
            or not sparse.use_fused_topk
        ):
            raise ValueError(
                "GLM-5.3 DFly2 needs physical KPool indices into an unsharded "
                "NoPE MLA cache. Enable fused DSA top-k and disable HiSparse and DCP."
            )

        # DFly indexes the KV pool directly. Only accept backend pairs whose
        # fused KPool output contains physical slots in both prefill and verify.
        impls = (sparse.dsa_prefill_impl, sparse.dsa_decode_impl)
        if self._dcut is not None:
            parallel = get_parallel()
            if (
                impls != ("tilelang", "tilelang")
                or sparse.dsa_index_kpool <= 1
                or parallel.attn_dp_enabled
                or parallel.attn_cp_size != 1
                or parallel.pp_size != 1
                or not backend.linear_attn_backend.supports_ragged_verify_graph
                or envs.SGLANG_TEST_RAGGED_VERIFY_FORCE_UNIFORM_CAPTURE.get()
            ):
                raise ValueError(
                    "DFLY D-Cut requires TileLang KPool, ragged KDA and TP-only decode"
                )
            # Only this physical-index, unsharded KPool path translates the
            # ragged layout to the rectangular DSA indexer plan.
            sparse.supports_ragged_verify_graph = True
        if impls == ("trtllm", "trtllm"):
            return
        if impls == ("tilelang", "tilelang") and (
            sparse.token_to_kv_pool.dtype == torch.bfloat16
        ):
            return
        raise ValueError(
            "GLM-5.3 DFly2 requires paged TRT-LLM DSA or TileLang DSA with "
            "BF16 KV cache for both prefill and decode."
        )

    def forward_batch_generation(
        self,
        batch: ScheduleBatch,
        on_publish=None,
        grammar_barrier=None,
        pp_proxy_tensors=None,
    ) -> GenerationBatchResult:
        extend = batch.forward_mode.is_extend() or batch.is_extend_in_batch
        if self.kda_commit_done is not None and (
            extend or batch.forward_mode.is_idle()
        ):
            # Non-verify steps bypass the wait in the draft graph.
            self.kda_commit_done.wait()
        if extend:
            return self._forward_prefill(batch, on_publish)
        if batch.forward_mode.is_idle():
            return self._forward_idle(on_publish)
        return self._forward_decode(batch, on_publish, grammar_barrier)

    def _forward_prefill(self, batch: ScheduleBatch, on_publish):
        result = self.target_worker.forward_batch_generation(
            batch, capture_hidden_mode=CaptureHiddenMode.LAST
        )
        result.new_seq_lens = batch.seq_lens
        if on_publish is not None:
            on_publish(result.new_seq_lens)
        if batch.forward_mode.is_idle():
            result.next_draft_input = DFlashDraftInputV2.create_idle_input(
                device=self.device
            )
            return result
        logits_output = result.logits_output
        bs = batch.batch_size()
        hidden = logits_output.hidden_states[:bs]
        topk = self._topk_capture[:, :bs]
        if get_disagg().disaggregation_mode == "prefill":
            result.dfly_pd_seed = self._make_pd_seed(batch, hidden, topk)
        else:
            self.state.write(
                req_pool_indices=batch.req_pool_indices,
                hidden=hidden,
                topk=topk,
            )
        logits_output.hidden_states = None
        result.next_draft_input = make_draft_input_v2(
            bonus_tokens=result.next_token_ids, new_seq_lens=batch.seq_lens
        )
        return result

    def _make_pd_seed(
        self, batch: ScheduleBatch, hidden: torch.Tensor, topk: torch.Tensor
    ) -> Optional[DFlyPDSeed]:
        final_chunk_rows = [
            i for i, req in enumerate(batch.reqs) if req is not batch.chunked_req
        ]
        if not final_chunk_rows:
            return None

        parallel = get_parallel()
        cp_size = parallel.attn_cp_size
        if cp_size > 1:
            # Interleave assigns flattened query row j to CP rank j % cp_size.
            # Use the same owner for short prefills that run on every rank.
            last_rows = [end - 1 for end in accumulate(batch.extend_lens)]
            cp_rank = parallel.attn_cp_rank
            missing_positions = topk.new_full((topk.shape[0], topk.shape[2]), -1)

        req_to_token = batch.req_to_token_pool.req_to_token
        seq_lens = batch.seq_lens_cpu.tolist()
        positions_by_request = []
        for i in final_chunk_rows:
            if cp_size > 1 and last_rows[i] % cp_size != cp_rank:
                positions_by_request.append(missing_positions)
                continue
            seq_len = seq_lens[i]
            positions_by_request.append(
                dfly_topk_to_token_positions(
                    req_to_token[:, :seq_len]
                    .index_select(0, batch.req_pool_indices[i : i + 1])
                    .squeeze(0),
                    topk[:, i],
                )
            )

        token_positions = torch.stack(positions_by_request).flatten(1)
        if cp_size > 1:
            # Only the owner has positions for a given request. Exchange
            # logical positions so peers need no knowledge of its KV slots.
            token_positions = (
                attn_cp_interleave_gather(token_positions)
                .unflatten(0, (cp_size, len(final_chunk_rows)))
                .amax(dim=0)
            )
        return DFlyPDSeed(
            hidden=(
                hidden.clone()
                if len(final_chunk_rows) == hidden.shape[0]
                else hidden[final_chunk_rows]
            ),
            token_positions=token_positions,
            batch_to_seed_row={
                batch_row: seed_row
                for seed_row, batch_row in enumerate(final_chunk_rows)
            },
        )

    def seed_disagg_decode(self, batch: ScheduleBatch) -> None:
        hidden = async_h2d_stack(
            [req.hidden_states_tensor for req in batch.reqs], device=self.device
        )
        token_positions = async_h2d_stack(
            [req.output_dsa_topk_indices for req in batch.reqs], device=self.device
        )
        topk = dfly_topk_to_local_slots(
            batch.req_to_token_pool.req_to_token,
            batch.req_pool_indices,
            token_positions,
        ).view(-1, self.dfly_config.num_layers, self.dfly_config.target_index_topk)
        self.state.write(
            req_pool_indices=batch.req_pool_indices,
            hidden=hidden,
            topk=topk.transpose(0, 1),
        )
        for req in batch.reqs:
            req.hidden_states_tensor = None
            req.output_dsa_topk_indices = None

    def _forward_idle(self, on_publish):
        next_draft_input = make_draft_input_v2(
            bonus_tokens=torch.empty((0,), dtype=torch.int64, device=self.device),
            new_seq_lens=torch.empty((0,), dtype=torch.int64, device=self.device),
        )
        if on_publish is not None:
            on_publish(next_draft_input.new_seq_lens)
        return GenerationBatchResult(
            logits_output=None,
            next_token_ids=torch.empty((0,), dtype=torch.int64, device=self.device),
            accept_lens=torch.empty((0,), dtype=torch.int32, device=self.device),
            next_draft_input=next_draft_input,
            speculative_num_draft_tokens=self.block_size,
            new_seq_lens=next_draft_input.new_seq_lens,
        )

    @torch.no_grad()
    def profile_dcut(self):
        cut = self._dcut
        if (
            cut is None
            or cut.ratio is not None
            or cut.table is not None
            or cut.profiles
        ):
            return
        # Capture and post-capture pool setup may have used different streams.
        torch.cuda.synchronize(self.device)
        mr = self.model_runner
        prior_read = mr.shared_read_done_event
        try:
            cut.profile_startup(mr, self._dcut_probe, get_parallel().tp_group)
        finally:
            # The scheduler consumes this marker for real batches only.
            mr.shared_read_done_event = prior_read

    def _dcut_probe(self, bs):
        """Time draft + packed verify + greedy acceptance without committing state."""
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
        )

        mr = self.model_runner
        runner = mr.decode_cuda_graph_runner
        width = self.block_size
        # As in capture, request 0 maps to the zero KV and Mamba sink slots.
        # Keep the full speculative window within the request table.
        prefix = min(
            2048,
            min(mr.model_config.context_len, mr.req_to_token_pool.row_width) - width,
        )
        if prefix < 1:
            raise ValueError("DFLY D-Cut profiling needs a full verify window")
        seq_lens = torch.full((bs,), prefix, device=self.device, dtype=torch.int32)
        ids = torch.full(
            (bs, width),
            self.dfly_config.mask_token_id,
            device=self.device,
            dtype=torch.int64,
        )
        ids[:, 0] = 0
        positions = (seq_lens[:, None] + self._block_offsets).flatten()
        dense = ForwardBatch(
            forward_mode=ForwardMode.TARGET_VERIFY,
            global_forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=bs,
            input_ids=ids.flatten(),
            req_pool_indices=torch.zeros(bs, dtype=torch.int64, device=self.device),
            seq_lens=seq_lens,
            orig_seq_lens=seq_lens,
            seq_lens_cpu=torch.full(
                (bs,), prefix + width, dtype=torch.int64, device="cpu"
            ),
            seq_lens_sum=bs * (prefix + width),
            max_seq_len_host=prefix + width,
            positions=positions,
            out_cache_loc=torch.zeros_like(positions),
            spec_algorithm=mr.spec_algorithm,
            spec_info=DFlashVerifyInput(ids.flatten(), positions, width),
            capture_hidden_mode=CaptureHiddenMode.FULL,
            can_run_decode_cuda_graph=True,
        )
        mr.runner_ids.bind_runner_slots(dense)
        budgets = self._dcut._budgets(bs, runner.capture_num_tokens)
        probe_costs = (
            torch.tensor(budgets, device=self.device),
            torch.ones(len(budgets), device=self.device),
        )
        logger.debug("DFLY D-Cut startup probe bs=%d prefix=%d", bs, prefix)

        def step(budget):
            # The eager draft (unlisted BS) overwrites its input in place.
            ids[:, 1:].fill_(self.dfly_config.mask_token_id)
            window, layout, candidates = self._draft_and_pack(
                dense, dense, budget, runner.capture_num_tokens, probe_costs=probe_costs
            )
            target = replace(
                dense,
                input_ids=window.verify_ids,
                positions=window.positions,
                out_cache_loc=window.verify_cache_loc,
                spec_info=DFlashVerifyInput(
                    window.verify_ids,
                    window.positions,
                    width,
                    ragged_verify_layout=layout,
                ),
                ragged_verify_layout=layout,
            )
            mr.runner_ids.bind_runner_slots(target)
            with forward_context(
                ForwardContext(attn_backend=mr.attn_backend), forward_batch=target
            ):
                output = runner.execute(target)
            logits = output.next_token_logits
            lp = mr.model.logits_processor
            if self._sharded_greedy_logits and lp.is_deferred_shard(logits):
                predicted = lp.deferred_argmax(logits)
            else:
                predicted = logits.argmax(dim=-1)
            masked, predicted = unpack_predictions(predicted, candidates, layout)
            matched, bonus = self._accept_greedy(masked, predicted)
            commit_accept(candidates, matched, bonus)

        return step

    def _draft_and_pack(self, batch, dense, budget, graph_grid, *, probe_costs=None):
        from sglang.kernels.ops.speculative.dspark.dspark_verify_window import (
            BuildRaggedVerifyWindow,
        )

        bs = len(batch.seq_lens)
        # Run the original full B6 draft once, before choosing the target
        # graph. The order matters: correction j needs the token from j-1.
        confidence = self._dcut.run_draft(self.model_runner, dense)
        layout = self._dcut.plan(
            confidence,
            budget,
            graph_grid,
            get_parallel().tp_group,
            self._tp_sync,
            probe_costs=probe_costs,
        )
        candidates = self.dfly.candidates_out[: bs * self.block_size].view(
            bs, self.block_size
        )
        window = BuildRaggedVerifyWindow.execute(
            batch=batch,
            layout=layout,
            draft_block_ids=candidates,
            draft_tokens=candidates[:, 1:],
            bs=bs,
            device=self.device,
            verify_num_draft_tokens=self.block_size,
            model_runner=self.model_runner,
        )
        return window, layout, candidates

    def _prepare_dcut(self, batch, draft_input, dense):
        from sglang.srt.speculative.dspark_components.dspark_planner import (
            ragged_capture_num_tokens,
        )

        grid = ragged_capture_num_tokens(model_runner=self.model_runner)
        budget = self._dcut.begin_step(len(batch.seq_lens), grid)
        window, layout, _ = self._draft_and_pack(batch, dense, budget, grid)
        batch.out_cache_loc = window.verify_cache_loc
        packed = DFlashVerifyInput(
            draft_token=window.verify_ids,
            positions=window.positions,
            draft_token_num=self.block_size,
            ragged_verify_layout=layout,
            live_seq_lens_cpu=batch.seq_lens_cpu,
            iteration_ids=dense.iteration_ids,
            iteration_cols=window.window_index,
        )
        return self._prepare_target(batch, draft_input, packed), layout

    def _forward_decode(self, batch: ScheduleBatch, on_publish, grammar_barrier):
        draft_input = batch.spec_info
        if not isinstance(draft_input, DFlashDraftInputV2):
            raise RuntimeError("DFLY expects DFlashDraftInputV2 on the running batch.")
        fwd_stream = torch.cuda.current_stream()
        record_stream_for_v2_verify(batch, None, fwd_stream)
        record_stream_each((draft_input.bonus_tokens,), fwd_stream)
        bs = len(batch.seq_lens)
        width = self.block_size
        prefix_lens = batch.seq_lens
        verify = self.model_runner.sampling_pipeline.plan_verify(
            batch, watermark_full_mask=False
        )

        verify_forward_batch = self._prepare_verify(batch, draft_input)
        layout = None
        if (
            self._dcut is not None
            and not batch.has_grammar
            and self._plain_greedy(verify)
            and envs.SGLANG_SIMULATE_ACC_LEN.get() <= 0
        ):
            verify_forward_batch, layout = self._prepare_dcut(
                batch, draft_input, verify_forward_batch
            )
        record_stream_each(
            (batch.input_ids, batch.out_cache_loc, verify_forward_batch.positions),
            fwd_stream,
        )
        target_out = self.target_worker.forward_batch_generation(
            batch=None, forward_batch=verify_forward_batch, is_verify=True
        )
        logits_output = target_out.logits_output
        target_predict = self._resolve_verify_logits(verify, logits_output)
        candidates = self.dfly.candidates_out[: bs * width].view(bs, width)
        accept_candidates = candidates
        if layout is not None:
            if target_predict is None:
                target_predict = logits_output.next_token_logits.argmax(dim=-1)
            accept_candidates, target_predict = unpack_predictions(
                target_predict, candidates, layout
            )
        grammar_tree = (
            GrammarTree.from_linear_chain(candidates) if batch.has_grammar else None
        )
        verify.build_grammar_mask(
            grammar_tree, logits_output=logits_output, barrier=grammar_barrier
        )
        sampling_info = batch.sampling_info
        verify_logits = logits_output.next_token_logits
        if sampling_info is not None and target_predict is None:
            verify_logits, sampling_info = verify.adjust(
                verify_logits,
                candidates,
                positions=verify_forward_batch.positions.view_as(candidates),
            )
        if target_predict is None:
            num_correct_drafts, bonus_tokens = self._accept(
                sampling_info, draft_input, candidates, verify_logits
            )
        else:
            num_correct_drafts, bonus_tokens = self._accept_greedy(
                accept_candidates, target_predict
            )
        out_tokens, commit_lens = commit_accept(
            candidates, num_correct_drafts, bonus_tokens
        )

        simulate_acc_len = envs.SGLANG_SIMULATE_ACC_LEN.get()
        if simulate_acc_len > 0:
            out_tokens, commit_lens, bonus_tokens, _ = (
                apply_dflash_simulated_acceptance(
                    candidates=candidates,
                    out_tokens=out_tokens,
                    commit_lens=commit_lens,
                    bonus=bonus_tokens,
                    simulate_acc_len=simulate_acc_len,
                    bs=bs,
                    block_size=width,
                    device=self.device,
                    prefix_lens=prefix_lens,
                )
            )
            num_correct_drafts = commit_lens.to(torch.int64) - 1

        new_seq_lens = prefix_lens + commit_lens.to(prefix_lens.dtype)
        if on_publish is not None:
            on_publish(new_seq_lens)
        verify.commit(
            VerifyAccept(tokens=out_tokens, accept_lens=commit_lens),
            logits_output=logits_output,
        )
        if isinstance(self.model_runner.attn_backend, HybridLinearAttnBackend):
            self._commit_kda(batch, commit_lens)
        starts = (
            layout.extend_start_loc
            if layout is not None
            else torch.arange(bs, device=self.device, dtype=torch.int64) * width
        )
        source_rows = starts + num_correct_drafts.to(torch.int64)
        self._commit_state(batch, logits_output.hidden_states, source_rows)
        logits_output.hidden_states = None

        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=out_tokens.reshape(-1),
            accept_lens=commit_lens,
            can_run_cuda_graph=target_out.can_run_cuda_graph,
            side_stream_done=self.kda_commit_done,
            next_draft_input=make_draft_input_v2(
                bonus_tokens=bonus_tokens, new_seq_lens=new_seq_lens
            ),
            speculative_num_draft_tokens=width,
            new_seq_lens=new_seq_lens,
            routed_experts_output=target_out.routed_experts_output,
            indexer_topk_output=target_out.indexer_topk_output,
        )

    def _commit_kda(self, batch: ScheduleBatch, commit_lens: torch.Tensor) -> None:
        bs, width = commit_lens.numel(), self.block_size
        stream = self._kda_commit_stream
        if stream is None:
            chain = torch.arange(bs * width, dtype=torch.int32, device=self.device)
            commit_mamba_states_after_verify(
                self.target_worker, batch, commit_lens, chain.view(bs, width), width
            )
            return

        # The next graph's metadata preparation can overwrite these views
        # *before* its draft. Snapshot the verify's working, track and ring
        # rows on the forward stream, never look up a live request table.
        slots = self.model_runner.attn_backend.forward_state_slots(
            bs, batch.mamba_track_indices
        )
        slots = ForwardStateSlots(
            slots.working.clone(),
            None if slots.track is None else slots.track.clone(),
            None if slots.ring is None else slots.ring.clone(),
        )
        stream.wait_stream(torch.cuda.current_stream())
        record_stream_each(
            (*slots, commit_lens, batch.seq_lens, batch.req_pool_indices), stream
        )
        with torch.cuda.stream(stream):
            chain = torch.arange(bs * width, dtype=torch.int32, device=self.device)
            commit_mamba_states_after_verify(
                self.target_worker,
                batch,
                commit_lens,
                chain.view(bs, width),
                width,
                state_slots=slots,
            )
            self.kda_commit_done.record()

    def _prepare_verify(
        self, batch: ScheduleBatch, draft_input: DFlashDraftInputV2
    ) -> ForwardBatch:
        bs = len(batch.seq_lens)
        width = self.block_size
        block_ids = torch.full(
            (bs, width),
            self.dfly_config.mask_token_id,
            dtype=torch.int64,
            device=self.device,
        )
        block_ids[:, 0] = draft_input.bonus_tokens
        positions = batch.seq_lens.to(torch.int64)[:, None] + self._block_offsets
        batch.out_cache_loc = assign_extend_cache_locs_func(
            req_pool_indices=batch.req_pool_indices,
            req_to_token=self.model_runner.req_to_token_pool.req_to_token,
            start_offset=batch.seq_lens,
            end_offset=batch.seq_lens + width,
            batch_size=bs,
            draft_token_num=width,
            device=self.device,
        )
        verify_input = DFlashVerifyInput(
            draft_token=block_ids.view(-1),
            positions=positions.view(-1),
            draft_token_num=width,
            custom_mask=None,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            live_seq_lens_cpu=batch.seq_lens_cpu,
        )
        return self._prepare_target(batch, draft_input, verify_input)

    def _prepare_target(self, batch, draft_input, verify_input):
        # The physical KPool plan stays rectangular even for a packed target.
        width = self.block_size
        seq_lens_cpu, seq_lens_sum = batch.seq_lens_cpu, batch.seq_lens_sum
        if seq_lens_cpu is not None:
            batch.seq_lens_cpu = seq_lens_cpu + width
            batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
        elif draft_input.nxt_kv_lens_cpu is not None:
            batch.seq_lens_cpu = draft_input.nxt_kv_lens_cpu
            batch.seq_lens_sum = int(draft_input.nxt_kv_lens_sum)
        try:
            verify_forward_batch, _ = verify_input.prepare_for_verify(
                batch, self.target_worker, defer_metadata_init=True
            )
        finally:
            batch.seq_lens_cpu, batch.seq_lens_sum = seq_lens_cpu, seq_lens_sum
        return verify_forward_batch

    @staticmethod
    def _plain_greedy(verify: VerifyStep) -> bool:
        info = verify.batch.sampling_info
        return (
            not verify.batch.return_logprob
            and not verify.route.adjusts_logits
            and (
                info is None
                or (info.is_all_greedy and info.sampling_mask_batch_indices is None)
            )
        )

    def _resolve_verify_logits(
        self, verify: VerifyStep, logits_output: LogitsProcessorOutput
    ) -> Optional[torch.Tensor]:
        """Return greedy predictions or restore full logits before sampling."""
        lp = getattr(self.model_runner.model, "logits_processor", None)
        logits = logits_output.next_token_logits
        if lp is None or logits is None or not lp.is_deferred_shard(logits):
            return None

        if self._sharded_greedy_logits and self._plain_greedy(verify):
            target_predict = lp.deferred_argmax(logits)
            if not self._logged_sharded_greedy:
                logger.info(
                    "DFLY sharded greedy verify active (rows=%d, shard=%d, vocab=%d)",
                    logits.shape[0],
                    logits.shape[1],
                    lp.vocab_size,
                )
                self._logged_sharded_greedy = True
            logits_output.next_token_logits = None
            return target_predict

        logits_output.next_token_logits = lp.finish_deferred_gather(logits)
        return None

    def _accept(self, sampling_info, draft_input, candidates, next_token_logits):
        if sampling_info is not None and not sampling_info.is_all_greedy:
            if not is_dflash_sampling_verify_available():
                raise RuntimeError(
                    "Sampled DFly verification requires the CUDA sampler"
                )
            num_correct_drafts, bonus_tokens = (
                compute_dflash_sampling_correct_drafts_and_bonus(
                    candidates=candidates,
                    next_token_logits=next_token_logits,
                    sampling_info=sampling_info,
                    max_top_k=draft_input.max_top_k,
                    uniform_top_k_value=draft_input.uniform_top_k_value,
                )
            )
            self._tp_sync.sync(SpecTpSyncSite.DFLY_ACCEPT_SAMPLE, num_correct_drafts)
            self._tp_sync.sync(SpecTpSyncSite.DFLY_ACCEPT_SAMPLE, bonus_tokens)
            return num_correct_drafts, bonus_tokens
        return self._accept_greedy(candidates, torch.argmax(next_token_logits, dim=-1))

    def _accept_greedy(self, candidates, target_predict):
        target_predict = target_predict.view(candidates.shape)
        self._tp_sync.sync(SpecTpSyncSite.DFLY_ACCEPT_GREEDY, target_predict)
        return compute_dflash_correct_drafts_and_bonus(
            candidates=candidates, target_predict=target_predict
        )

    def _commit_state(
        self,
        batch: ScheduleBatch,
        hidden_states: torch.Tensor,
        source_rows: torch.Tensor,
    ) -> None:
        self.state.write(
            req_pool_indices=batch.req_pool_indices,
            hidden=hidden_states[source_rows],
            topk=self._topk_capture[:, source_rows],
        )
