from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.arg_groups import cp_tp_group_sharing_hook, speculative_hook
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.arg_groups.overrides import _a2a_ep_size, run_post_process_pass
from sglang.srt.layers import logits_processor
from sglang.srt.layers.attention.dsa import kpool_prefill_cuda_graph
from sglang.srt.layers.attention.dsa.dsa_indexer_kpool import IndexerKPool
from sglang.srt.layers.cp.interleave import InterleaveContextParallelMetadata
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative import dfly_worker_v2
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dfly_utils import (
    DFlyRequestState,
    has_valid_dfly_pd_positions,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestDFlyCacheCompatibility(CustomTestCase):
    def test_tilelang_can_share_only_plain_paged_bf16_kv(self):
        """A raw FP8 pool or logical top-k indices cannot use the BF16 draft read."""
        sparse = Mock(spec=dfly_worker_v2.DeepseekSparseAttnBackend)
        sparse.dsa_prefill_impl = sparse.dsa_decode_impl = "tilelang"
        sparse.qk_rope_head_dim = 0
        sparse.attn_dcp_size = 1
        sparse.hisparse_coordinator = None
        sparse.use_fused_topk = True
        sparse.token_to_kv_pool = SimpleNamespace(dtype=torch.bfloat16)
        hybrid = Mock(spec=dfly_worker_v2.HybridLinearAttnBackend)
        hybrid.full_attn_backend = sparse
        worker = object.__new__(dfly_worker_v2.DFlyWorkerV2)
        worker.model_runner = SimpleNamespace(attn_backend=hybrid)

        worker.init_attention_backends()

        sparse.token_to_kv_pool.dtype = torch.float8_e4m3fn
        with self.assertRaisesRegex(ValueError, "TileLang DSA with BF16 KV cache"):
            worker.init_attention_backends()

        sparse.token_to_kv_pool.dtype = torch.bfloat16
        sparse.use_fused_topk = False
        with self.assertRaisesRegex(ValueError, "physical KPool indices"):
            worker.init_attention_backends()

    def test_cp_validation_only_allows_group_sharing_on_pd_prefill(self):
        model = SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=["Glm5NextForConditionalGeneration"]
            )
        )
        linear = SimpleNamespace(linear_num_key_heads=16, linear_num_value_heads=16)
        for mode in ("prefill", "decode", "null"):
            with self.subTest(mode=mode):
                args = ServerArgs(
                    model_path="target",
                    device="cuda",
                    tp_size=4,
                    attn_cp_size=4,
                    enable_prefill_cp=True,
                    cp_strategy="interleave",
                    disaggregation_mode=mode,
                    disaggregation_transfer_backend="mooncake",
                    speculative_algorithm="DFLY",
                    speculative_num_draft_tokens=6,
                )
                with patch.object(
                    cp_tp_group_sharing_hook, "mambaish_config", return_value=linear
                ):
                    if mode != "prefill":
                        with self.assertRaisesRegex(ValueError, "DFLY on PD prefill"):
                            cp_tp_group_sharing_hook.resolve_cp_tp_group_sharing(
                                args, model
                            )
                        with self.assertRaisesRegex(ValueError, "requires PD prefill"):
                            speculative_hook._handle_dfly(args)
                        continue

                    cp_tp_group_sharing_hook.resolve_cp_tp_group_sharing(args, model)
                    self.assertTrue(resolved_view(args).enable_cp_tp_group_sharing)
                    speculative_hook._handle_dfly(args)
                    self.assertEqual(resolved_view(args).speculative_num_steps, 1)

    def test_pd_prefill_cp_admits_only_hopper_nvfp4_megamoe_with_full_ep(self):
        linear = SimpleNamespace(linear_num_key_heads=16, linear_num_value_heads=16)
        for sm90, quantization, ep_size, error in (
            (True, "modelopt_fp4", 1, None),
            (True, "modelopt_fp4", 4, None),
            (True, "modelopt_fp4", 2, "EP to span the TP group"),
            (True, "fp8", 4, "ModelOpt NVFP4 on SM90"),
            (False, "modelopt_fp4", 4, "ModelOpt NVFP4 on SM90"),
        ):
            with self.subTest(sm90=sm90, quantization=quantization, ep_size=ep_size):
                args = ServerArgs(
                    model_path="target",
                    device="cuda",
                    tp_size=4,
                    ep_size=ep_size,
                    moe_a2a_backend="megamoe",
                    attn_cp_size=4,
                    enable_prefill_cp=True,
                    cp_strategy="interleave",
                    disaggregation_mode="prefill",
                    disaggregation_transfer_backend="mooncake",
                    speculative_algorithm="DFLY",
                    speculative_num_draft_tokens=6,
                )
                model = SimpleNamespace(
                    hf_config=SimpleNamespace(
                        architectures=["Glm5NextForConditionalGeneration"]
                    ),
                    quantization=quantization,
                )
                with (
                    patch.object(
                        cp_tp_group_sharing_hook, "mambaish_config", return_value=linear
                    ),
                    patch.object(
                        cp_tp_group_sharing_hook,
                        "get_platform",
                        return_value=SimpleNamespace(is_sm90=sm90),
                    ),
                ):
                    if error:
                        with self.assertRaisesRegex(ValueError, error):
                            cp_tp_group_sharing_hook.resolve_cp_tp_group_sharing(
                                args, model
                            )
                        continue
                    cp_tp_group_sharing_hook.resolve_cp_tp_group_sharing(args, model)
                    run_post_process_pass(args, _a2a_ep_size)
                    speculative_hook._handle_dfly(args)
                    self.assertTrue(resolved_view(args).enable_cp_tp_group_sharing)
                    self.assertEqual(resolved_view(args).ep_size, 4)


class TestDFlyPDSeed(CustomTestCase):
    def test_cp_final_chunk_seed_uses_owner_slots_with_eager_and_breakable_capture(
        self,
    ):
        worker = object.__new__(dfly_worker_v2.DFlyWorkerV2)
        reqs = [object(), object(), object()]
        hidden = torch.tensor([[1.0], [2.0], [3.0]])
        req_to_token = torch.tensor(
            [[11, 13, 12, 14, 15], [21, 22, 23, 0, 0], [32, 33, 31, 0, 0]],
            dtype=torch.int32,
        )
        for extend_lens, use_breakable in (
            ([5, 3, 2], False),
            ([5, 3, 2], True),
            ([1, 1, 1], False),
        ):
            with self.subTest(extend_lens=extend_lens, use_breakable=use_breakable):
                cp_size = 4
                is_sharded = sum(extend_lens) >= cp_size
                if is_sharded:
                    query_slots = torch.tensor(
                        [[-1, -1]] * 4
                        + [[13, 11]]
                        + [[-1, -1]] * 2
                        + [[22, -1], [-1, -1], [31, 32]],
                        dtype=torch.int32,
                    )
                    last_owner = 1
                else:
                    query_slots = torch.tensor(
                        [[13, 11], [22, -1], [31, 32]], dtype=torch.int32
                    )
                    last_owner = 2
                expected_by_rank = torch.full((cp_size, 2, 2), -1, dtype=torch.int32)
                expected_by_rank[0, 0] = torch.tensor([1, 0])
                expected_by_rank[last_owner, 1] = torch.tensor([2, 0])
                for cp_rank in range(cp_size):
                    with get_parallel().override(
                        attn_cp_rank=cp_rank, attn_cp_size=cp_size
                    ):
                        shifted_slots = query_slots + cp_rank * 100 * (query_slots > 0)
                        topk = (
                            shifted_slots[cp_rank::cp_size]
                            if is_sharded
                            else shifted_slots
                        )
                        metadata = (
                            InterleaveContextParallelMetadata(
                                per_rank_actual_token=[4] * cp_size,
                                per_rank_logical_token=[3, 3, 2, 2],
                            )
                            if is_sharded
                            else None
                        )
                        forward_batch = SimpleNamespace(
                            forward_mode=ForwardMode.EXTEND,
                            attn_cp_metadata=metadata,
                            extend_num_tokens=sum(extend_lens),
                            extend_seq_lens_cpu=extend_lens,
                            extend_seq_lens=torch.tensor(extend_lens),
                        )
                        indexer = SimpleNamespace(
                            dfly_topk_capture=torch.full((3, 2), 999, dtype=torch.int32)
                        )
                        if use_breakable:
                            indexer._capture_dfly_prefill_topk = lambda topk, batch: (
                                IndexerKPool._capture_dfly_prefill_topk(
                                    indexer, topk, batch
                                )
                            )
                            indexer._forward_cuda_impl = Mock(return_value=topk)
                            graph_buffer = torch.empty((4, 2), dtype=torch.int32)
                            with patch.object(
                                kpool_prefill_cuda_graph,
                                "get_tc_piecewise_forward_context",
                                return_value=SimpleNamespace(
                                    forward_batch=forward_batch
                                ),
                            ):
                                kpool_prefill_cuda_graph._kpool_indexer_prefill_with_output(
                                    indexer,
                                    graph_buffer,
                                    graph_buffer,
                                    graph_buffer,
                                    graph_buffer,
                                    0,
                                )
                            self.assertTrue(
                                torch.equal(graph_buffer[: len(topk)], topk)
                            )
                            self.assertTrue(torch.all(graph_buffer[len(topk) :] == -1))
                        else:
                            IndexerKPool._capture_dfly_prefill_topk(
                                indexer, topk, forward_batch
                            )
                        if is_sharded:
                            for batch_row, owner in enumerate((0, 3, 1)):
                                if cp_rank != owner:
                                    self.assertEqual(
                                        indexer.dfly_topk_capture[batch_row].tolist(),
                                        [-1, -1],
                                    )
                        batch = SimpleNamespace(
                            reqs=reqs,
                            chunked_req=reqs[1],
                            extend_lens=extend_lens,
                            req_pool_indices=torch.arange(3),
                            seq_lens_cpu=torch.tensor([5, 3, 3]),
                            req_to_token_pool=SimpleNamespace(
                                req_to_token=req_to_token
                                + cp_rank * 100 * (req_to_token > 0)
                            ),
                        )

                        def gather(local_positions):
                            torch.testing.assert_close(
                                local_positions, expected_by_rank[cp_rank]
                            )
                            return expected_by_rank.flatten(0, 1)

                        with patch.object(
                            dfly_worker_v2,
                            "attn_cp_interleave_gather",
                            side_effect=gather,
                        ):
                            seed = worker._make_pd_seed(
                                batch, hidden, indexer.dfly_topk_capture.unsqueeze(0)
                            )
                        self.assertEqual(seed.batch_to_seed_row, {0: 0, 2: 1})
                        self.assertEqual(seed.hidden.tolist(), [[1.0], [3.0]])
                        self.assertEqual(
                            seed.token_positions.tolist(), [[1, 0], [2, 0]]
                        )

    def test_prefill_seed_uses_only_final_chunk_rows(self):
        worker = object.__new__(dfly_worker_v2.DFlyWorkerV2)
        worker._topk_capture = torch.tensor(
            [[[12, -1], [21, 22], [31, 33]]], dtype=torch.int32
        )
        forward = Mock()
        worker._target_worker = SimpleNamespace(forward_batch_generation=forward)
        first, chunked, last = object(), object(), object()
        req_to_token = torch.tensor(
            [[21, 22, 0], [33, 32, 31], [11, 12, 0]], dtype=torch.int32
        )

        def run_prefill(reqs, pool_indices, seq_lens, hidden):
            forward.return_value = GenerationBatchResult(
                logits_output=SimpleNamespace(hidden_states=hidden),
                next_token_ids=torch.arange(len(reqs)),
            )
            batch = SimpleNamespace(
                reqs=reqs,
                chunked_req=chunked,
                batch_size=lambda: len(reqs),
                forward_mode=SimpleNamespace(is_idle=lambda: False),
                req_pool_indices=torch.tensor(pool_indices),
                seq_lens=seq_lens,
                seq_lens_cpu=seq_lens,
                req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
            )
            return worker._forward_prefill(batch, None)

        with (
            get_context().override_server_args(disaggregation_mode="prefill"),
            patch.object(
                dfly_worker_v2,
                "dfly_topk_to_token_positions",
                wraps=dfly_worker_v2.dfly_topk_to_token_positions,
            ) as map_positions,
        ):
            hidden = torch.tensor([[1.0], [2.0], [3.0]])
            intermediate = run_prefill([chunked], [0], torch.tensor([2]), hidden[1:2])
            self.assertIsNone(intermediate.dfly_pd_seed)
            self.assertIsNone(intermediate.logits_output.hidden_states)
            map_positions.assert_not_called()

            mixed = run_prefill(
                [first, chunked, last], [2, 0, 1], torch.tensor([2, 2, 3]), hidden
            )
            self.assertEqual(map_positions.call_count, 2)

        seed = mixed.dfly_pd_seed
        self.assertEqual(seed.batch_to_seed_row, {0: 0, 2: 1})
        self.assertEqual(seed.hidden.tolist(), [[1.0], [3.0]])
        self.assertEqual(seed.token_positions.tolist(), [[1, -1], [2, 0]])

    def test_seed_follows_request_positions_across_different_allocators(self):
        """Config-only prefill exports a seed even when draft weights are unavailable."""
        prefill_slots = torch.tensor([30, 31, 11, 12, 9], dtype=torch.int32)
        prefill_topk = torch.tensor(
            [[11, 30, -1, -1, -1], [9, 12, 31, -1, -1]], dtype=torch.int32
        )
        hidden = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
        result = SimpleNamespace(
            logits_output=SimpleNamespace(hidden_states=hidden.unsqueeze(0)),
            next_token_ids=torch.tensor([6]),
        )
        indexers = [SimpleNamespace(topk_output_width=5) for _ in range(2)]
        target_model = SimpleNamespace(
            config=SimpleNamespace(model_type="glm5_next_text"),
            layers=[
                SimpleNamespace(self_attn=SimpleNamespace(indexer=indexer))
                for indexer in indexers
            ],
        )
        target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                model=SimpleNamespace(model=target_model),
                device="cpu",
                model_config=SimpleNamespace(context_len=8192),
            ),
            forward_batch_generation=Mock(return_value=result),
        )
        draft_model_config = SimpleNamespace(
            model_path="draft-config",
            hf_config=SimpleNamespace(
                architectures=["DFlyGlm53DraftModel"],
                num_hidden_layers=2,
                qk_rope_head_dim=0,
                index_kpool=4,
                dflash_config={
                    "target_kv_layers": [0, 1],
                    "block_size": 6,
                    "mask_token_id": 7,
                    "target_index_topk": 2,
                    "mtp_fusion": "slot0",
                    "causal": True,
                    "hidden_correction": {
                        "attentive": {
                            "source_layer": 1,
                            "block_mode": "gated",
                            "block_kv_in": "hidden_embed",
                        },
                    },
                },
            ),
        )
        prefill_batch = SimpleNamespace(
            reqs=[object()],
            chunked_req=None,
            batch_size=lambda: 1,
            forward_mode=SimpleNamespace(is_idle=lambda: False),
            req_pool_indices=torch.tensor([0]),
            seq_lens=torch.tensor([5]),
            seq_lens_cpu=torch.tensor([5]),
            req_to_token_pool=SimpleNamespace(req_to_token=prefill_slots.unsqueeze(0)),
        )
        with (
            get_context().override_server_args(
                disaggregation_mode="prefill",
                speculative_num_draft_tokens=6,
                speculative_draft_model_path="draft-config",
            ) as server_args,
            get_parallel().override(tp_rank=0, tp_group=SimpleNamespace(world_size=1)),
            patch.object(
                dfly_worker_v2.ModelConfig,
                "from_server_args",
                return_value=draft_model_config,
            ),
            patch.object(
                dfly_worker_v2,
                "load_srt_model",
                side_effect=AssertionError("Prefill tried to load draft weights"),
            ),
        ):
            prefill_worker = dfly_worker_v2.DFlyWorkerV2(
                server_args, gpu_id=0, nccl_port=0, target_worker=target_worker
            )
            prefill_worker.alloc_memory_pool(
                req_to_token_pool=prefill_batch.req_to_token_pool
            )
            self.assertIsNone(prefill_worker.state)
            for indexer, topk in zip(indexers, prefill_topk):
                indexer.dfly_topk_capture[0].copy_(topk)
            prefill_worker._forward_prefill(prefill_batch, None)

        config = prefill_worker.dfly_config
        positions = result.dfly_pd_seed.token_positions[0]
        self.assertEqual(positions.tolist(), [2, 0, -1, -1, -1, 4, 3, 1, -1, -1])
        self.assertTrue(
            has_valid_dfly_pd_positions(positions, num_layers=2, width=5, seq_len=5)
        )
        self.assertFalse(
            has_valid_dfly_pd_positions(positions, num_layers=2, width=5, seq_len=4)
        )
        self.assertFalse(
            has_valid_dfly_pd_positions(
                positions.masked_fill(torch.arange(10) < 5, -1),
                num_layers=2,
                width=5,
                seq_len=5,
            )
        )

        worker = object.__new__(dfly_worker_v2.DFlyWorkerV2)
        worker.device = torch.device("cpu")
        worker.dfly_config = config
        worker.state = DFlyRequestState(
            pool_size=3,
            hidden_size=2,
            num_layers=2,
            target_topk=5,
            dtype=torch.bfloat16,
            device=worker.device,
        )
        req = SimpleNamespace(
            hidden_states_tensor=result.dfly_pd_seed.hidden[0],
            output_dsa_topk_indices=positions,
        )
        batch = SimpleNamespace(
            reqs=[req],
            req_pool_indices=torch.tensor([2]),
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.tensor(
                    [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [45, 46, 71, 72, 23]]
                )
            ),
        )

        worker.seed_disagg_decode(batch)

        torch.testing.assert_close(worker.state.hidden[2], hidden)
        self.assertEqual(
            worker.state.topk[:, 2].tolist(),
            [[71, 45, -1, -1, -1], [23, 72, 46, -1, -1]],
        )
        self.assertTrue((worker.state.topk[:, :2] == -1).all())
        self.assertIsNone(req.hidden_states_tensor)
        self.assertIsNone(req.output_dsa_topk_indices)

    def test_prebuilt_batch_relays_the_first_bonus_token(self):
        batch = SimpleNamespace(
            enable_overlap=True,
            req_pool_indices=torch.tensor([2]),
            seq_lens=torch.tensor([5]),
        )
        future_map = Mock()
        bonus_tokens = torch.tensor([6])
        inputs = SpeculativeAlgorithm.DFLY.build_disagg_draft_input(
            batch, bonus_tokens, future_map
        )

        self.assertIsInstance(inputs, DFlashDraftInputV2)
        torch.testing.assert_close(inputs.bonus_tokens, bonus_tokens)
        torch.testing.assert_close(inputs.new_seq_lens, batch.seq_lens)
        future_map.publish.assert_called_once_with(
            batch.req_pool_indices, batch.seq_lens
        )
        self.assertIs(future_map.stash.call_args.args[0], batch.req_pool_indices)
        torch.testing.assert_close(
            future_map.stash.call_args.args[1].bonus_tokens, bonus_tokens
        )


def _tp_verify_worker():
    worker = object.__new__(dfly_worker_v2.DFlyWorkerV2)
    lp = object.__new__(logits_processor.LogitsProcessor)
    torch.nn.Module.__init__(lp)
    lp.do_tensor_parallel_all_gather = True
    lp.use_attn_tp_group = False
    lp.do_tensor_parallel_all_gather_dp_attn = False
    lp.use_tp_lm_head_all_to_all = False
    lp.defer_verify_gather = lp.defer_plain_gather = False
    lp.final_logit_softcapping = None
    lp.vocab_size = 15
    worker.model_runner = SimpleNamespace(model=SimpleNamespace(logits_processor=lp))
    worker._tp_sync = Mock()
    return worker, lp


def test_dfly_sharded_greedy_tp4_matches_full_accept(monkeypatch):
    """Two B6 requests, a rank tie, a padded vocab column and a partial accept."""
    worker, lp = _tp_verify_worker()
    worker._init_sharded_greedy_logits()
    assert lp.defer_verify_gather and lp.defer_plain_gather
    candidates = torch.tensor([[0, 4, 7, 8, 2, 3], [5, 14, 1, 6, 7, 8]])
    scores = torch.zeros(12, 16)
    scores[torch.arange(12), [4, 7, 8, 2, 3, 13, 14, 1, 9, 7, 8, 9]] = 1
    scores[0, 12] = 1
    scores[:, 15] = 100  # padding must never win
    full = scores[:, : lp.vocab_size]
    shards = scores.chunk(4, dim=1)
    info = SimpleNamespace(is_all_greedy=True, sampling_mask_batch_indices=None)
    verify = SimpleNamespace(
        batch=SimpleNamespace(return_logprob=False, sampling_info=info),
        route=SimpleNamespace(adjusts_logits=False),
    )
    expected = worker._accept(info, None, candidates, full)
    assert expected[0].tolist() == [5, 2]
    assert expected[1].tolist() == [13, 9]

    def local_max(logits, softcap, valid, offset):
        values, ids = logits[:, :valid].max(dim=1)
        return torch.stack((values, ids + offset), dim=1)

    def gather(dst, local):
        assert local.shape == (12, 2)
        peers = dst.view(4, 12, 2)
        for rank, shard in enumerate(shards):
            peers[rank].copy_(local_max(shard, None, 4 if rank < 3 else 3, rank * 4))
        torch.testing.assert_close(local, peers[group.rank_in_group])

    group = SimpleNamespace(world_size=4, all_gather_into_tensor=gather)
    monkeypatch.setattr(logits_processor, "softcap_row_argmax", local_max)
    monkeypatch.setattr(
        logits_processor, "get_parallel", lambda: SimpleNamespace(tp_group=group)
    )
    for rank, shard in enumerate(shards):
        group.rank_in_group = rank
        output = SimpleNamespace(next_token_logits=shard)
        predictions = worker._resolve_verify_logits(verify, output)
        assert output.next_token_logits is None
        torch.testing.assert_close(predictions, full.argmax(dim=-1))
        actual = worker._accept_greedy(candidates, predictions)
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("reason", ["sample", "mask", "adjust", "logprob"])
def test_dfly_sharded_verify_restores_full_logits(reason):
    worker, lp = _tp_verify_worker()
    worker._init_sharded_greedy_logits()
    info = SimpleNamespace(
        is_all_greedy=reason != "sample",
        sampling_mask_batch_indices=torch.tensor([0]) if reason == "mask" else None,
    )
    verify = SimpleNamespace(
        batch=SimpleNamespace(return_logprob=reason == "logprob", sampling_info=info),
        route=SimpleNamespace(adjusts_logits=reason == "adjust"),
    )
    shard = torch.ones(6, 4, dtype=torch.bfloat16)
    lp._logits_gatherer = Mock(return_value=shard.repeat(1, 4))
    output = SimpleNamespace(next_token_logits=shard)
    assert worker._resolve_verify_logits(verify, output) is None
    lp._logits_gatherer.assert_called_once_with(shard)
    torch.testing.assert_close(output.next_token_logits, torch.ones(6, 15))


def test_dfly_sharded_verify_does_not_defer_tp1():
    worker, lp = _tp_verify_worker()
    lp.do_tensor_parallel_all_gather = False
    worker._init_sharded_greedy_logits()
    assert not lp.defer_verify_gather and not lp.defer_plain_gather


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("dcut", [False, True])
def test_dfly_greedy_verify_commits_same_rows(monkeypatch, sharded, dcut):
    worker, lp = _tp_verify_worker()
    worker.device = torch.device("cpu")
    worker.block_size = 6
    worker.dfly = SimpleNamespace(candidates_out=torch.arange(12))
    draft = DFlashDraftInputV2.create_idle_input(device=worker.device)
    draft.bonus_tokens = torch.tensor([0, 6])
    batch = SimpleNamespace(
        spec_info=draft,
        seq_lens=torch.tensor([100, 200]),
        req_pool_indices=torch.tensor([2, 1]),
        input_ids=None,
        out_cache_loc=None,
        has_grammar=False,
        return_logprob=False,
        sampling_info=SimpleNamespace(
            is_all_greedy=True, sampling_mask_batch_indices=None
        ),
    )
    predictions = torch.tensor([1, 2, 14, 4, 5, 6, 7, 8, 9, 10, 11, 12])
    if dcut:
        from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout

        layout = RaggedVerifyLayout.from_verify_lens_device(
            verify_lens=torch.tensor([2, 4]), graph_num_tokens=6
        )
        worker._dcut = Mock()
        worker._prepare_dcut = Mock(
            return_value=(SimpleNamespace(positions=torch.arange(6)), layout)
        )
        predictions = predictions[[0, 1, 6, 7, 8, 9]]
    logits = torch.nn.functional.one_hot(predictions, num_classes=15).float()
    if sharded:
        worker._init_sharded_greedy_logits()
        lp.deferred_argmax = Mock(return_value=predictions)
        logits = logits[:, :4]
    output = SimpleNamespace(next_token_logits=logits, hidden_states=None)
    target = SimpleNamespace(
        logits_output=output,
        can_run_cuda_graph=True,
        routed_experts_output=None,
        indexer_topk_output=None,
    )
    step = SimpleNamespace(
        batch=batch,
        route=SimpleNamespace(adjusts_logits=False),
        build_grammar_mask=Mock(),
        adjust=Mock(return_value=(logits, batch.sampling_info)),
        commit=Mock(),
    )
    worker.model_runner.attn_backend = object()
    worker.model_runner.sampling_pipeline = SimpleNamespace(
        plan_verify=lambda *_a, **_k: step
    )
    worker._target_worker = SimpleNamespace(
        forward_batch_generation=Mock(return_value=target)
    )
    worker._prepare_verify = Mock(
        return_value=SimpleNamespace(positions=torch.arange(12))
    )
    worker._commit_state = Mock()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(dfly_worker_v2, "make_draft_input_v2", lambda **_: None)

    result = worker._forward_decode(batch, None, None)
    if dcut:
        assert result.accept_lens.tolist() == [2, 4]
        assert result.new_seq_lens.tolist() == [102, 204]
        assert result.next_token_ids[:2].tolist() == [1, 2]
        assert result.next_token_ids[6:10].tolist() == [7, 8, 9, 10]
        assert worker._commit_state.call_args.args[2].tolist() == [1, 5]
    else:
        assert result.accept_lens.tolist() == [3, 6]
        assert result.new_seq_lens.tolist() == [103, 206]
        assert result.next_token_ids[:3].tolist() == [1, 2, 14]
        assert result.next_token_ids[6:].tolist() == [7, 8, 9, 10, 11, 12]
        assert worker._commit_state.call_args.args[2].tolist() == [2, 11]
    step.commit.assert_called_once()
    if sharded:
        step.adjust.assert_not_called()
        lp.deferred_argmax.assert_called_once_with(logits)
        assert output.next_token_logits is None
    elif dcut:
        step.adjust.assert_not_called()
    else:
        step.adjust.assert_called_once()
        assert output.next_token_logits is logits


@pytest.mark.parametrize("deferred", [False, True])
def test_dfly_accept_uses_grammar_and_verify_adjustments(monkeypatch, deferred):
    device = torch.device("cpu")
    draft_input = DFlashDraftInputV2.create_idle_input(device=device)
    draft_input.bonus_tokens = torch.tensor([1])
    batch = SimpleNamespace(
        spec_info=draft_input,
        seq_lens=torch.tensor([11]),
        req_pool_indices=torch.tensor([0]),
        input_ids=None,
        out_cache_loc=None,
        sampling_info=object(),
        has_grammar=True,
        return_logprob=False,
    )
    candidates = torch.tensor([[1, 2, 3, 4, 5, 6]])
    positions = torch.arange(11, 17)
    logits = torch.zeros(6, 16)
    patched_logits = torch.ones_like(logits)
    patched_info = object()
    logits_output = SimpleNamespace(next_token_logits=logits, hidden_states=None)
    result = SimpleNamespace(
        logits_output=logits_output,
        can_run_cuda_graph=True,
        routed_experts_output=None,
        indexer_topk_output=None,
    )
    barrier = Mock()
    tree = object()
    seen = []

    def build_mask(tree_arg, *, logits_output, barrier):
        assert tree_arg is tree
        assert logits_output.next_token_logits is logits
        barrier()
        seen.append("grammar")

    def adjust(logits_arg, tokens, *, positions):
        assert seen == ["grammar"]
        assert logits_arg is logits
        torch.testing.assert_close(tokens, candidates)
        torch.testing.assert_close(positions, torch.arange(11, 17).view(1, 6))
        seen.append("adjust")
        return patched_logits, patched_info

    def accept(info, inp, tokens, logits_arg):
        assert seen == ["grammar", "adjust"]
        assert (
            info is patched_info and inp is draft_input and logits_arg is patched_logits
        )
        torch.testing.assert_close(tokens, candidates)
        seen.append("accept")
        return torch.tensor([0]), torch.tensor([9])

    step = SimpleNamespace(
        batch=batch,
        route=SimpleNamespace(adjusts_logits=True),
        build_grammar_mask=build_mask,
        adjust=adjust,
        commit=Mock(),
    )
    worker = object.__new__(dfly_worker_v2.DFlyWorkerV2)
    worker.device = device
    worker.block_size = candidates.shape[1]
    worker.dfly = SimpleNamespace(candidates_out=candidates.flatten())
    worker._target_worker = SimpleNamespace(
        forward_batch_generation=Mock(return_value=result)
    )
    worker.model_runner = SimpleNamespace(
        model=object(),
        attn_backend=object(),
        sampling_pipeline=SimpleNamespace(plan_verify=Mock(return_value=step)),
    )
    if deferred:
        _, lp = _tp_verify_worker()
        worker.model_runner.model = SimpleNamespace(logits_processor=lp)
        worker._init_sharded_greedy_logits()
        lp.finish_deferred_gather = Mock(return_value=logits)
        logits_output.next_token_logits = logits[:, :4]
    worker._prepare_verify = Mock(return_value=SimpleNamespace(positions=positions))
    worker._dcut = Mock()
    worker._prepare_dcut = Mock()
    worker._commit_state = Mock()
    worker._accept = accept
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(
        dfly_worker_v2.GrammarTree, "from_linear_chain", Mock(return_value=tree)
    )
    monkeypatch.setattr(dfly_worker_v2, "make_draft_input_v2", lambda **_: None)

    decoded = worker._forward_decode(batch, None, barrier)

    worker._prepare_dcut.assert_not_called()
    assert seen == ["grammar", "adjust", "accept"]
    barrier.assert_called_once()
    assert decoded.accept_lens.tolist() == [1]
    assert decoded.new_seq_lens.tolist() == [12]
    assert decoded.next_token_ids[0].item() == 9
    step.commit.assert_called_once()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
