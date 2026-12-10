from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.runtime_context import get_context, get_parallel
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


class TestDFlyPDSeed(CustomTestCase):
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


def test_dfly_accept_uses_grammar_and_verify_adjustments(monkeypatch):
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

    step = SimpleNamespace(build_grammar_mask=build_mask, adjust=adjust, commit=Mock())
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
    worker._prepare_verify = Mock(return_value=SimpleNamespace(positions=positions))
    worker._commit_state = Mock()
    worker._accept = accept
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: None)
    monkeypatch.setattr(
        dfly_worker_v2.GrammarTree, "from_linear_chain", Mock(return_value=tree)
    )
    monkeypatch.setattr(dfly_worker_v2, "make_draft_input_v2", lambda **_: None)

    decoded = worker._forward_decode(batch, None, barrier)

    assert seen == ["grammar", "adjust", "accept"]
    barrier.assert_called_once()
    assert decoded.accept_lens.tolist() == [1]
    assert decoded.new_seq_lens.tolist() == [12]
    assert decoded.next_token_ids[0].item() == 9
    step.commit.assert_called_once()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
