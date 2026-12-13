"""DFly2 commit ownership across graph metadata reuse and verify replays."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardStateSlots
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.glm5_next_dfly import DFlyGlm53DraftModel
from sglang.srt.speculative import dfly_worker_v2, spec_utils
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")
register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")


def _fixture(device, state=None):
    slots = ForwardStateSlots(
        *(
            torch.tensor(pair, dtype=torch.int32, device=device)
            for pair in ([2, 1], [4, 3], [1, 0])
        )
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        req_pool_indices=torch.arange(2, device=device),
        seq_lens=torch.tensor([7, 9], device=device),
        mamba_track_indices=slots.track,
        tree_cache=SimpleNamespace(page_size=1),
    )
    pool = SimpleNamespace(
        replayssm_cache_base=None,
        replayssm_spec_fold=True,
        replayssm_is_kda=True,
        replayssm_request_ring=True,
        get_speculative_mamba2_params_all_layers=lambda: state,
    )
    worker = object.__new__(dfly_worker_v2.DFlyWorkerV2)
    worker.block_size = 6
    worker.device = device
    worker.dfly = SimpleNamespace(
        candidates_out=torch.empty(12, dtype=torch.int64, device=device),
        kda_commit_done=None,
    )
    worker.model_runner = SimpleNamespace(
        model=None,
        model_config=None,
        token_to_kv_pool=SimpleNamespace(
            layer_router=SimpleNamespace(part_view=lambda _: pool)
        ),
        attn_backend=SimpleNamespace(forward_state_slots=lambda bs, track: slots),
    )
    worker._target_worker = SimpleNamespace(model_runner=worker.model_runner)
    return worker, batch, slots


class TestDFlyKDAOverlap(CustomTestCase):
    def test_plain_commit_keeps_accepted_steps_without_tracking(self):
        """The ordinary scatter must target the original rows even without a ring."""
        worker, batch, slots = _fixture("cpu")
        batch.mamba_track_indices = None
        runner = worker.model_runner
        runner.token_to_kv_pool.layer_router.part_view(None).replayssm_spec_fold = False
        runner.attn_backend.forward_state_slots = lambda *_: ForwardStateSlots(
            slots.working
        )
        scatter = runner.attn_backend.update_mamba_state_after_mtp_verify = Mock()
        worker._kda_commit_stream = Mock()
        worker.kda_commit_done = Mock()
        with (
            patch.object(torch.cuda, "stream", return_value=nullcontext()),
            patch.object(torch.cuda, "current_stream", return_value=None),
            patch.object(spec_utils, "mambaish_config", return_value=True),
        ):
            worker._commit_kda(batch, torch.tensor([1, 5], dtype=torch.int32))
        slots.working.fill_(-1)
        args = scatter.call_args.kwargs
        self.assertEqual(args["state_slots"].working.tolist(), [2, 1])
        self.assertEqual(args["last_correct_step_indices"].tolist(), [0, 4])
        self.assertIsNone(args["mamba_steps_to_track"])

    def test_commit_owns_verify_indices_until_next_draft(self):
        """Next-batch staging must not retarget an enqueued replay or track write."""
        worker, batch, slots = _fixture("cpu")
        worker._kda_commit_stream = Mock()
        worker.kda_commit_done = Mock()
        with (
            patch.object(torch.cuda, "stream", return_value=nullcontext()),
            patch.object(torch.cuda, "current_stream", return_value=None),
            patch.object(spec_utils, "mambaish_config", return_value=True),
            patch.object(spec_utils, "mamba_track_grid", return_value=8),
            patch(
                "sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode."
                "commit_kda_replayssm_after_verify"
            ) as fold,
        ):
            worker._commit_kda(batch, torch.tensor([3, 6], dtype=torch.int32))
            # Graph replay reuses the same metadata storage before verify.
            for buf in slots:
                buf.fill_(-1)
        args = fold.call_args.kwargs
        self.assertEqual(args["state_batch_indices"].tolist(), [2, 1])
        self.assertEqual(args["mamba_track_indices"].tolist(), [4, 3])
        self.assertEqual(args["ring_indices"].tolist(), [1, 0])
        self.assertEqual(args["last_correct_step_indices"].tolist(), [2, 5])
        self.assertEqual(args["mamba_steps_to_track"].tolist(), [0, -1])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA event wait nodes required")
    def test_graph_waits_for_each_new_replayssm_commit(self):
        """A graph captured before any real commit must see each new state."""

        def rand(*shape):
            return torch.randn(*shape, device="cuda")

        state = SimpleNamespace(
            temporal=rand(2, 5, 1, 64, 64),
            replayssm_rawv=rand(2, 5, 1, 6, 64).bfloat16(),
            replayssm_rawk=rand(2, 5, 1, 6, 64).bfloat16(),
            replayssm_g=-rand(2, 5, 1, 6, 64).sigmoid(),
            replayssm_beta=rand(2, 5, 1, 6).sigmoid(),
            conv=[rand(2, 5, 64, 3)],
            intermediate_conv_window=[rand(2, 2, 6, 64, 3)],
        )
        worker, batch, _ = _fixture("cuda", state)
        ids = torch.arange(12, device="cuda")
        seen = torch.empty_like(state.temporal)
        conv = torch.empty_like(state.conv[0])
        initial = state.temporal.clone(), state.conv[0].clone()
        with (
            patch.object(spec_utils, "mambaish_config", return_value=True),
            patch.object(spec_utils, "mamba_track_grid", return_value=8),
            patch.object(
                dfly_worker_v2,
                "get_schedule",
                return_value=SimpleNamespace(disable_overlap_schedule=False),
            ),
            patch.object(
                dfly_worker_v2,
                "get_memory",
                return_value=SimpleNamespace(
                    enable_unified_memory=False, enable_hierarchical_cache=False
                ),
            ),
            patch.object(
                dfly_worker_v2, "get_stream", return_value=torch.cuda.Stream()
            ),
        ):
            # Same ring, working slots, track slots and sequence of accepts.
            # Warm the real Triton kernels before testing the side stream.
            reference = []
            for step in (1, 6, 3):
                lengths = torch.tensor([step, 2], dtype=torch.int32, device="cuda")
                worker._commit_kda(batch, lengths)
                reference.append(
                    (lengths, state.temporal.clone(), state.conv[0].clone())
                )
            state.temporal.copy_(initial[0])
            state.conv[0].copy_(initial[1])
            worker._init_kda_commit_overlap()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                DFlyGlm53DraftModel._finish_draft(worker.dfly, ids)
                seen.copy_(state.temporal)
                conv.copy_(state.conv[0])
            for lengths, expected_ssm, expected_conv in reference:
                # Delay the producer so a missing or capture-time-only wait
                # is visible even for a tiny synthetic state.
                with torch.cuda.stream(worker._kda_commit_stream):
                    torch.cuda._sleep(10_000_000)
                worker._commit_kda(batch, lengths)
                graph.replay()
                worker.kda_commit_done.wait()
                torch.testing.assert_close(seen, expected_ssm, rtol=0, atol=0)
                torch.testing.assert_close(conv, expected_conv, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
