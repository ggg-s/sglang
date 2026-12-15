"""DFly2 D-Cut invariants on CPU. No checkpoint or accelerator required."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

from sglang.kernels.ops.speculative.dflash import (
    compute_dflash_correct_drafts_and_bonus,
)
from sglang.srt.layers.attention.dsa.dsa_indexer_kpool import _kpool_verify_rows
from sglang.srt.speculative.dflash_utils import commit_accept
from sglang.srt.speculative.dfly_dcut import (
    DFlyDCut,
    best_budget,
    select_draft_token,
    unpack_predictions,
)
from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestDFlyDCut(CustomTestCase):
    def test_tp_top1_and_partition(self):
        """Empty shards and ties must agree with the unpadded global softmax."""
        logits = torch.tensor([[2.0, 1.0, 2.0, 1.0, -1.0], [-3.0, 0.0, 2.0, 3.0, 8.0]])
        shards = logits.split([2, 2, 1, 0], dim=1)
        parts = []
        for start, values in zip((0, 2, 4, 5), shards):
            if values.size(1):
                score, token = values.max(-1)
                token = (token + start).int()
            else:
                score = torch.full((2,), -torch.inf)
                token = torch.zeros(2, dtype=torch.int32)
            parts.append(
                torch.stack(
                    (score, token.view(torch.float32), values.logsumexp(-1)), -1
                )
            )
        for rank, (start, values) in enumerate(zip((0, 2, 4, 5), shards)):

            def gather(output, local):
                torch.testing.assert_close(local, parts[rank], rtol=0, atol=0)
                output.copy_(torch.cat(parts))

            group = SimpleNamespace(world_size=4, all_gather_into_tensor=gather)
            ids, prob = select_draft_token(values, start, group)
            torch.testing.assert_close(ids, logits.argmax(-1))
            torch.testing.assert_close(prob, logits.softmax(-1).amax(-1))
        ids, prob = select_draft_token(logits, 0, None)
        torch.testing.assert_close(prob, logits.softmax(-1).amax(-1))

    def test_budget_allocates_across_requests(self):
        """Score prefix products, reserve every anchor and round only the graph."""
        cut = DFlyDCut("0.5", 6)
        conf = torch.tensor(
            [[0.99] * 5, [0.4, 0.99, 0.99, 0.99, 0.99], [0.8, 0.1, 0.1, 0.1, 0.1]]
        )
        layout = cut.plan(conf, cut.begin_step(3), [6, 12, 18], None, Mock())
        self.assertEqual(layout.verify_lens.tolist(), [6, 1, 2])
        self.assertEqual(layout.extend_start_loc.tolist(), [0, 6, 7])
        self.assertEqual(layout.graph_num_tokens, 12)
        tie = cut.plan(torch.ones(3, 5), 5, None, None, Mock())
        self.assertEqual(tie.verify_lens.tolist(), [2, 2, 1])
        self.assertEqual(DFlyDCut("0.01", 6).begin_step(4), 4)
        for setting in ("-1", "nan", "1.2", "bogus"):
            with self.assertRaises(ValueError):
                DFlyDCut(setting, 6)

    def test_fixed_ratios_match_cumulative_logprob_reference(self):
        rng = torch.Generator().manual_seed(123)
        for bs in (1, 3, 8, 16):
            prob = torch.rand((bs, 5), generator=rng)
            scores = prob.log().cumsum(1).flatten()
            for ratio in (0.1, 0.25, 0.5, 0.75, 1.0):
                count = max(0, math.ceil(bs * 6 * ratio) - bs)
                selected = scores.topk(count).indices
                expected = 1 + torch.bincount(selected // 5, minlength=bs)
                cut = DFlyDCut(str(ratio), 6)
                layout = cut.plan(prob, cut.begin_step(bs), None, None, Mock())
                self.assertEqual(layout.verify_lens.tolist(), expected.tolist())

    def test_auto_uses_current_confidence_and_anchor_gain(self):
        """Anchor-only throughput must win when all draft confidence is low."""
        cut = DFlyDCut("auto", 6)
        self.assertEqual(cut.begin_step(1, [6, 12]), 6)
        self.assertEqual(cut._budgets(2, [6, 12]), [6, 12])
        costs = torch.tensor([1.0, 1.4, 2.0])
        budgets = torch.tensor([2, 6, 12])
        self.assertEqual(int(best_budget(torch.full((2, 5), 0.1), budgets, costs)), 0)
        self.assertEqual(int(best_budget(torch.ones(2, 5), budgets, costs)), 2)
        self.assertEqual(
            int(best_budget(torch.ones(2, 5), budgets, torch.tensor([1.0, 1.4, 5.0]))),
            1,
        )

    def test_startup_probes_once_and_uses_slowest_tp_rank(self):
        cut = DFlyDCut("auto", 6)
        grid = [6, 12]
        mr = SimpleNamespace(
            device="cpu",
            max_running_requests=2,
            decode_cuda_graph_runner=SimpleNamespace(
                ragged_verify_mode=True,
                max_bs=2,
                capture_bs=[1, 2],
                capture_num_tokens=grid,
            ),
        )
        group = SimpleNamespace(
            world_size=4, device_group=object(), rank_in_group=0, broadcast=Mock()
        )
        steps = {1: Mock(), 2: Mock()}
        elapsed = iter([8, 10, 12])

        def event(**kwargs):
            obj = Mock()
            obj.elapsed_time.side_effect = lambda end: next(elapsed)
            return obj

        def reduce(times, **kwargs):
            self.assertIs(kwargs["op"], torch.distributed.ReduceOp.MAX)
            self.assertIs(kwargs["group"], group.device_group)
            if len(times) == 2:
                times[1] = 1.5

        with (
            patch.object(torch.cuda, "Event", side_effect=event),
            patch.object(torch.distributed, "all_reduce", side_effect=reduce),
        ):
            cut.profile_startup(mr, steps.get, group)
            cut.profile_startup(mr, steps.get, group)
        self.assertEqual(steps[1].call_count, 13)
        self.assertEqual(
            [c.args[0] for c in steps[2].call_args_list], [6] * 13 + [12] * 13
        )
        self.assertEqual(cut.profiles[2].sample_batch_tokens, grid)
        self.assertEqual(cut.profiles[2].sample_steps_per_sec, [1000, 1000 / 1.5])
        self.assertIsNone(cut.begin_step(2, grid))
        conf = torch.ones(2, 5)
        self.assertEqual(cut.plan(conf, None, grid, group, Mock()).graph_num_tokens, 12)
        group.broadcast.side_effect = lambda choice, src: choice.zero_()
        self.assertEqual(cut.plan(conf, None, grid, group, Mock()).graph_num_tokens, 6)

    def test_missing_bs_uses_larger_probe_and_monotonic_costs(self):
        cut = DFlyDCut("auto", 6)
        grid = [6, 12, 24, 48]
        mr = SimpleNamespace(
            device="cpu",
            max_running_requests=5,
            decode_cuda_graph_runner=SimpleNamespace(
                ragged_verify_mode=True,
                max_bs=8,
                capture_bs=[1, 2, 4, 8],
                capture_num_tokens=grid,
            ),
        )
        with patch(
            "sglang.srt.speculative.dfly_dcut._measure_step_ms",
            side_effect=[1, 1, 2, 1, 2, 1.9, 1, 2, 3],
        ):
            cut.profile_startup(
                mr, Mock(), SimpleNamespace(world_size=1, rank_in_group=0)
            )
        self.assertEqual(list(cut.profiles), [1, 2, 4, 5])
        self.assertEqual(cut.profiles[4].sample_steps_per_sec, [1000, 500, 500])
        budgets = cut._budgets(3, grid)
        _, costs = cut._costs(3, budgets, grid, "cpu")
        torch.testing.assert_close(costs, torch.tensor([0.001, 0.002, 0.002]))
        self.assertEqual(cut.begin_step(6, grid), 27)

    def test_skip_startup_with_ratio_external_table_or_no_graph(self):
        from sglang.srt.speculative.dspark_components import dspark_sps

        build = Mock()
        mr = SimpleNamespace(decode_cuda_graph_runner=None)
        DFlyDCut("0.5", 6).profile_startup(mr, build, None)
        table = dspark_sps.profile_sps_table(probes=[(6, 500), (12, 400)])
        with patch.object(dspark_sps, "load_sps_table_from_path", return_value=table):
            external = DFlyDCut("auto", 6, "profile.json")
        external.profile_startup(mr, build, None)
        self.assertIsNone(external.begin_step(2))
        auto = DFlyDCut("auto", 6)
        auto.profile_startup(mr, build, None)
        self.assertEqual(auto.begin_step(2), 9)
        build.assert_not_called()

    def test_worker_restores_scheduler_marker_even_if_profiling_fails(self):
        from sglang.srt.speculative import dfly_worker_v2

        worker = object.__new__(dfly_worker_v2.DFlyWorkerV2)
        worker.device = torch.device("cpu")
        original = object()
        worker.model_runner = SimpleNamespace(shared_read_done_event=original)
        worker._dcut = DFlyDCut("auto", 6)

        def failed_probe(mr, make_step, group):
            mr.shared_read_done_event = object()
            raise RuntimeError("probe failed")

        with (
            patch.object(torch.cuda, "synchronize"),
            patch.object(dfly_worker_v2, "get_parallel"),
            patch.object(worker._dcut, "profile_startup", side_effect=failed_probe),
            self.assertRaisesRegex(RuntimeError, "probe failed"),
        ):
            worker.profile_dcut()
        self.assertIs(worker.model_runner.shared_read_done_event, original)

    def test_probe_uses_sink_rows_and_never_commits_request_state(self):
        from sglang.kernels.ops.speculative.dspark import dspark_verify_window
        from sglang.srt.speculative import dfly_worker_v2

        worker = object.__new__(dfly_worker_v2.DFlyWorkerV2)
        worker._dcut = DFlyDCut("auto", 6)
        worker._dcut.run_draft = Mock(return_value=torch.ones(2, 5))
        worker.block_size = 6
        worker._block_offsets = torch.arange(6)
        worker.device = torch.device("cpu")
        worker._tp_sync = Mock()
        worker.dfly_config = SimpleNamespace(mask_token_id=7)
        worker.dfly = SimpleNamespace(candidates_out=torch.arange(12))
        worker._commit_kda = Mock()
        worker._commit_state = Mock()
        runner = SimpleNamespace(
            capture_num_tokens=[6, 12],
            execute=Mock(
                return_value=SimpleNamespace(next_token_logits=torch.ones(6, 16))
            ),
        )
        worker.model_runner = SimpleNamespace(
            model=Mock(),
            model_config=SimpleNamespace(context_len=1024),
            spec_algorithm=Mock(),
            attn_backend=Mock(),
            runner_ids=Mock(),
            decode_cuda_graph_runner=runner,
            req_to_token_pool=SimpleNamespace(
                row_width=512, req_to_token=torch.zeros(3, 512)
            ),
        )
        with (
            patch.object(dfly_worker_v2, "get_parallel"),
            patch.object(
                dspark_verify_window,
                "assign_extend_cache_locs_func",
                return_value=torch.zeros(6, dtype=torch.long),
            ),
        ):
            dfly_worker_v2.get_parallel().tp_group.world_size = 1
            worker._dcut_probe(2)(6)
        target = runner.execute.call_args.args[0]
        self.assertEqual(target.req_pool_indices.tolist(), [0, 0])
        self.assertEqual(target.seq_lens.tolist(), [506, 506])
        self.assertEqual(target.out_cache_loc.count_nonzero().item(), 0)
        self.assertEqual(target.ragged_verify_layout.verify_lens.tolist(), [3, 3])
        self.assertEqual(worker._dcut._logged, set())
        worker._commit_state.assert_not_called()
        worker._commit_kda.assert_not_called()

    def test_draft_replay_refreshes_inputs_and_keeps_target_separate(self):
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
            FullCudaGraphBackend,
        )

        cut = DFlyDCut("0.5", 6)
        self.assertEqual(cut.capture_slots(24, 32), 8)
        self.assertEqual(cut.capture_slots(24, 4), 4)
        backend = MagicMock(spec=FullCudaGraphBackend)
        backend.can_run.return_value = False
        runner = SimpleNamespace(backend=backend, model_runner=Mock())
        runner.model_runner.decode_cuda_graph_runner = runner
        target = ForwardBatch(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=4,
            input_ids=torch.zeros(12, dtype=torch.long),
            req_pool_indices=torch.zeros(4, dtype=torch.long),
            seq_lens=torch.ones(4, dtype=torch.int32),
            seq_lens_sum=4,
            out_cache_loc=torch.zeros(12, dtype=torch.long),
            positions=torch.zeros(12, dtype=torch.long),
        )
        cut.capture_draft(runner, 2, target)
        backend.can_run.return_value = True
        batch = SimpleNamespace(
            batch_size=2,
            input_ids=torch.arange(12),
            positions=torch.arange(100, 112),
            req_pool_indices=torch.tensor([1, 3]),
        )
        for req in (1, 2):
            batch.req_pool_indices[0] = req
            batch.input_ids[0] = req
            cut.run_draft(runner.model_runner, batch)
            _, dense = backend.replay.call_args.args
            torch.testing.assert_close(dense.req_pool_indices, batch.req_pool_indices)
            torch.testing.assert_close(dense.input_ids, batch.input_ids)
            torch.testing.assert_close(dense.positions, batch.positions)
        self.assertEqual(target.input_ids.count_nonzero().item(), 0)
        self.assertEqual(target.req_pool_indices.count_nonzero().item(), 0)

    def test_worker_packs_ids_positions_and_iteration_columns(self):
        from sglang.kernels.ops.speculative.dspark import dspark_verify_window
        from sglang.srt.speculative import dfly_worker_v2

        worker = object.__new__(dfly_worker_v2.DFlyWorkerV2)
        worker._dcut = DFlyDCut("0.4", 6)
        worker._dcut.run_draft = Mock(return_value=torch.tensor([[0.1] * 5, [0.9] * 5]))
        worker.block_size = 6
        worker.device = torch.device("cpu")
        worker._tp_sync = Mock()
        worker.dfly = SimpleNamespace(candidates_out=torch.arange(10, 22))
        worker.model_runner = SimpleNamespace(
            decode_cuda_graph_runner=SimpleNamespace(
                ragged_verify_mode=True, capture_num_tokens=[6, 12]
            ),
            req_to_token_pool=SimpleNamespace(req_to_token=None),
        )
        worker._prepare_target = lambda batch, draft, packed: packed
        batch = SimpleNamespace(
            seq_lens=torch.tensor([50, 60]),
            seq_lens_cpu=None,
            req_pool_indices=torch.tensor([2, 4]),
        )
        dense = SimpleNamespace(iteration_ids=object())
        with (
            patch.object(dfly_worker_v2, "get_parallel"),
            patch.object(
                dspark_verify_window,
                "assign_extend_cache_locs_func",
                return_value=torch.tensor([101, 201, 202, 203, 204]),
            ),
        ):
            packed, layout = worker._prepare_dcut(batch, None, dense)
        self.assertEqual(layout.verify_lens.tolist(), [1, 4])
        self.assertIs(packed.iteration_ids, dense.iteration_ids)
        self.assertEqual(packed.iteration_cols.tolist(), [0, 6, 7, 8, 9, -1])
        self.assertEqual(packed.draft_token.tolist(), [10, 16, 17, 18, 19, 0])
        self.assertEqual(packed.positions.tolist(), [50, 60, 61, 62, 63, 0])
        self.assertEqual(batch.out_cache_loc.tolist(), [101, 201, 202, 203, 204, 0])

    def test_kpool_padded_and_packed_rows(self):
        """A graph's spare slots must never write KPool state for a real request."""
        layout = RaggedVerifyLayout.from_verify_lens_device(
            verify_lens=torch.tensor([2, 1, 3, 0]), graph_num_tokens=6
        )
        loc = torch.tensor([101, 102, 201, 301, 0, 0])
        unpack, pack, cache, live = _kpool_verify_rows(layout, 6, loc, 6)
        self.assertEqual(live.tolist(), [2, 1, 1, 0])
        self.assertEqual(pack.tolist(), [0, 1, 6, 12, 13, 14])
        self.assertEqual(cache[pack].tolist(), loc.tolist())
        self.assertEqual(unpack[pack].tolist(), list(range(6)))
        self.assertEqual(cache.count_nonzero().item(), 4)

    def test_mixed_accept_and_state_rows(self):
        """A correct guess just beyond the cut is a bonus, not another draft."""
        candidates = torch.arange(18).reshape(3, 6)
        layout = RaggedVerifyLayout.from_verify_lens_device(
            verify_lens=torch.tensor([1, 3, 6]), graph_num_tokens=12
        )
        predictions = torch.tensor([1, 7, 8, 9, 13, 99, 15, 16, 17, 18, 0, 0])
        kept, dense = unpack_predictions(predictions, candidates, layout)
        matched, bonus = compute_dflash_correct_drafts_and_bonus(
            candidates=kept, target_predict=dense
        )
        tokens, lens = commit_accept(kept, matched, bonus)
        self.assertEqual(lens.tolist(), [1, 3, 2])
        self.assertEqual(bonus.tolist(), [1, 9, 99])
        self.assertEqual((layout.extend_start_loc + matched).tolist(), [0, 3, 5])
        self.assertEqual(tokens[1, :3].tolist(), [7, 8, 9])
        self.assertEqual(tokens[2, :2].tolist(), [13, 99])


if __name__ == "__main__":
    unittest.main()
