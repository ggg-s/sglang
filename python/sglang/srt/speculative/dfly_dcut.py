"""D-Cut for GLM DFly2, following vLLM's DFlash keep-ratio policy.

Set SGLANG_DFLY_DCUT on the decode worker only. 0 keeps the original
combined draft/verify path. 1 runs the split path without pruning. A ratio
such as 0.5 keeps ceil(B * width * ratio) rows including B mandatory anchors.
auto compares 25/50/75/100% budgets using this block's draft probabilities
and either a supplied SPS table or startup CUDA timings per batch size. The
adaptive choice synchronizes once to select the target graph on the host.

Only plain greedy batches take this path. Correction always runs to completion.
"""

from __future__ import annotations

import bisect
import logging
import math
import time
from dataclasses import replace
from itertools import accumulate

import torch

logger = logging.getLogger(__name__)

# Same probe settings as the vLLM DFlash D-Cut profiler.
_PROFILE_WARMUPS = 3
_PROFILE_STEPS = 10
_FALLBACK_RATIO = 0.75


def select_draft_token(logits, start, group):
    """Global top-1 and its probability, with one small TP gather per slot.

    Each shard contributes max, token id and log partition. Empty/padded
    vocabulary rows must not contribute to either the winner or partition.
    """
    if logits.shape[-1]:
        logits = logits.float()
        score, token = logits.max(dim=-1)
        token = token.to(torch.int32) + start
        log_z = logits.logsumexp(dim=-1)
    else:
        score = logits.new_full((len(logits),), -torch.inf, dtype=torch.float32)
        token = torch.zeros_like(score, dtype=torch.int32)
        log_z = score
    if group is not None and group.world_size > 1:
        local = torch.stack((score, token.view(torch.float32), log_z), dim=-1)
        gathered = local.new_empty((group.world_size * len(local), 3))
        group.all_gather_into_tensor(gathered, local)
        parts = gathered.view(group.world_size, len(local), 3)
        score, rank = parts[..., 0].max(dim=0)
        token = parts[..., 1].view(torch.int32).gather(0, rank[None])[0]
        log_z = parts[..., 2].logsumexp(dim=0)
    confidence = (score - log_z).clamp_max(0).exp().nan_to_num(0.0)
    return token.long(), confidence


def token_budget(bs, width, ratio):
    return max(bs, math.ceil(bs * width * ratio))


def target_rows(budget, graph_grid):
    from sglang.srt.speculative.ragged_verify import round_up_grid

    if graph_grid and budget <= graph_grid[-1]:
        return round_up_grid(total=budget, grid=graph_grid)
    return budget


def best_budget(confidence, budgets, costs):
    """Maximize (anchors + expected accepted drafts) / measured step time."""
    from sglang.kernels.ops.speculative.dspark.dspark_schedule import (
        compute_sort_survival,
    )

    bs = confidence.size(0)
    survival = compute_sort_survival(confidence).flatten().sort(descending=True).values
    gains = torch.nn.functional.pad(survival.cumsum(0), (1, 0))
    return ((bs + gains[budgets - bs]) / costs).argmax()


def _measure_step_ms(step, budget):
    for _ in range(_PROFILE_WARMUPS):
        step(budget)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(_PROFILE_STEPS):
        step(budget)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / _PROFILE_STEPS


class DFlyDCut:
    """vLLM-style fixed ratio or current-block cost-aware pruning."""

    def __init__(self, setting, width, table_path=None):
        from sglang.srt.speculative.dspark_components.dspark_planner import (
            DSparkScheduleConfig,
        )
        from sglang.srt.speculative.dspark_components.dspark_sps import (
            load_sps_table_from_path,
        )

        self.ratio = None if setting == "auto" else float(setting)
        if self.ratio is not None and not 0 < self.ratio <= 1:
            raise ValueError("SGLANG_DFLY_DCUT must be 0, auto or a ratio in (0, 1]")
        self.width = width
        self.cfg = DSparkScheduleConfig(gamma=width - 1, survival_eps=0.0)
        self.table = (
            load_sps_table_from_path(table_path)
            if table_path and self.ratio is None
            else None
        )
        self.profiles = {}
        self._warned_unprofiled = False
        self._draft_inputs = {}
        self._cost_tensors = {}
        self._logged = set()

    def capture_slots(self, rows, max_bs):
        # KPool expands the indexer to slots * width. Bound slots by the
        # smallest possible budget instead of paying for rows * width.
        ratio = self.ratio or 0.25
        return bisect.bisect_right(
            range(1, max_bs + 1),
            rows,
            key=lambda bs: token_budget(bs, self.width, ratio),
        )

    @staticmethod
    def _draft(model_runner, batch):
        from sglang.srt.layers.moe.utils import (
            speculative_moe_a2a_backend_context,
            speculative_moe_backend_context,
        )
        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
        )
        from sglang.srt.runtime_context import get_model

        model = model_runner.model
        with (
            forward_context(
                ForwardContext(attn_backend=model_runner.attn_backend),
                forward_batch=batch,
            ),
            get_model().override(shared_experts=model.shared_experts_config),
            speculative_moe_backend_context(),
            speculative_moe_a2a_backend_context(),
        ):
            return model.dfly.draft_into_verify(
                batch.input_ids, batch.positions, batch, with_confidence=True
            )

    def capture_draft(self, runner, bs, target):
        """Capture a dense draft independently of the target's token tier."""
        from sglang.srt.model_executor.runner.shape_key import ShapeKey
        from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
            FullCudaGraphBackend,
        )

        if not isinstance(runner.backend, FullCudaGraphBackend):
            return
        key = ShapeKey(size=bs, variant_label="dfly_draft")
        if runner.backend.can_run(target, key):
            return
        # The draft reads request ids and DFly state only, never target
        # attention metadata. Its input ids are overwritten by correction.
        dense = replace(
            target,
            batch_size=bs,
            input_ids=torch.zeros_like(target.input_ids),
            req_pool_indices=torch.zeros_like(target.req_pool_indices[:bs]),
            seq_lens=target.seq_lens[:bs],
            positions=torch.zeros_like(target.positions),
            ragged_verify_layout=None,
        )
        runner.backend.capture_one(
            key, lambda: self._draft(runner.model_runner, dense), capture_inputs=dense
        )
        self._draft_inputs[bs] = (key, dense)

    def run_draft(self, model_runner, batch):
        runner = model_runner.decode_cuda_graph_runner
        saved = self._draft_inputs.get(batch.batch_size)
        if runner is None or saved is None:
            return self._draft(model_runner, batch)
        key, dense = saved
        if not runner.backend.can_run(batch, key):
            return self._draft(model_runner, batch)
        with runner.backend.replay_session():
            dense.req_pool_indices.copy_(batch.req_pool_indices)
            dense.input_ids.copy_(batch.input_ids)
            dense.positions.copy_(batch.positions)
            return runner.backend.replay(key, dense)

    def profile_startup(self, model_runner, make_step, group):
        """Build a DSpark SPS table per draft batch size, indexed by target rows."""
        from sglang.srt.speculative.dspark_components.dspark_sps import (
            profile_sps_table,
        )

        if self.ratio is not None or self.table is not None or self.profiles:
            return
        runner = model_runner.decode_cuda_graph_runner
        if runner is None or not getattr(runner, "ragged_verify_mode", False):
            logger.warning(
                "DFLY D-Cut auto has no compact decode graphs. Using ratio %.2f.",
                _FALLBACK_RATIO,
            )
            self._warned_unprofiled = True
            return

        grid = runner.capture_num_tokens
        limit = min(runner.max_bs, model_runner.max_running_requests)
        if limit < 1:
            return
        sizes = sorted({bs for bs in runner.capture_bs if 0 < bs <= limit} | {limit})
        started = time.perf_counter()
        if group.rank_in_group == 0:
            logger.info(
                "DFLY D-Cut profiling batch_sizes=%s warmups=%d steps=%d",
                sizes,
                _PROFILE_WARMUPS,
                _PROFILE_STEPS,
            )
        tables = {}
        for bs in sizes:
            budgets = self._budgets(bs, grid)
            rows = [target_rows(n, grid) for n in budgets]
            step = make_step(bs)
            times = torch.tensor(
                [_measure_step_ms(step, n) for n in budgets],
                dtype=torch.float32,
                device=model_runner.device,
            )
            # Use the slowest rank for each tier. Local timing noise must
            # never cause ranks to enter different target graphs.
            if group.world_size > 1:
                torch.distributed.all_reduce(
                    times, op=torch.distributed.ReduceOp.MAX, group=group.device_group
                )
            measured = times.tolist()
            if any(not math.isfinite(t) or t <= 0 for t in measured):
                raise ValueError(f"Invalid DFLY D-Cut timings for bs={bs}: {measured}")
            # Monotonic envelope as in vLLM: suppress timing inversions.
            costs = list(accumulate(measured, max))
            tables[bs] = profile_sps_table(
                probes=[(n, 1000.0 / ms) for n, ms in zip(rows, costs)]
            )
            if group.rank_in_group == 0:
                logger.info(
                    "DFLY D-Cut startup SPS bs=%d target_rows=%s measured_ms=%s sps=%s",
                    bs,
                    rows,
                    measured,
                    tables[bs].sample_steps_per_sec,
                )
        self.profiles = tables
        self._cost_tensors.clear()
        for bs in sizes:
            self._costs(bs, self._budgets(bs, grid), grid, model_runner.device)
        if group.rank_in_group == 0:
            logger.info(
                "DFLY D-Cut startup SPS ready in %.2f s", time.perf_counter() - started
            )

    def begin_step(self, bs, graph_grid=None):
        if self.ratio is not None:
            return token_budget(bs, self.width, self.ratio)
        budgets = self._budgets(bs, graph_grid)
        if len(budgets) == 1:
            return budgets[0]
        if self.table is not None or (self.profiles and bs <= max(self.profiles)):
            return None
        if not self._warned_unprofiled:
            logger.warning(
                "DFLY D-Cut auto lacks a startup profile for bs=%d. Using ratio %.2f.",
                bs,
                _FALLBACK_RATIO,
            )
            self._warned_unprofiled = True
        return token_budget(bs, self.width, _FALLBACK_RATIO)

    def _budgets(self, bs, graph_grid):
        # A larger budget on the same CUDA graph costs the same target work.
        # Keep the largest candidate per tier to avoid fitting timing noise.
        tiers = {}
        for i in range(1, 5):
            budget = token_budget(bs, self.width, i / 4)
            tiers[target_rows(budget, graph_grid)] = budget
        return list(tiers.values())

    def _costs(self, bs, budgets, graph_grid, device):
        from sglang.srt.speculative.dspark_components.dspark_sps import (
            SpsAdditiveCostTable,
        )

        if bs not in self._cost_tensors:
            rows = [target_rows(n, graph_grid) for n in budgets]
            if self.table is None:
                # For a missing batch size use the next larger probe and
                # compare corresponding keep ratios, as in vLLM.
                probe_bs = min(size for size in self.profiles if size >= bs)
                table = self.profiles[probe_bs]
                by_ratio = {
                    token_budget(bs, self.width, i / 4): target_rows(
                        token_budget(probe_bs, self.width, i / 4), graph_grid
                    )
                    for i in range(1, 5)
                }
                costs = [1.0 / table.lookup(by_ratio[n]) for n in budgets]
            elif isinstance(self.table, SpsAdditiveCostTable):
                costs = [self.table.step_time(num_reqs=bs, budget=n - bs) for n in rows]
            else:
                costs = [1.0 / self.table.lookup(n) for n in rows]
            if any(not math.isfinite(t) or t <= 0 for t in costs):
                raise ValueError("DFLY D-Cut requires positive finite step times")
            self._cost_tensors[bs] = (
                torch.tensor(budgets, device=device),
                torch.tensor(costs, dtype=torch.float32, device=device),
            )
        return self._cost_tensors[bs]

    def plan(self, confidence, budget, graph_grid, group, tp_sync, *, probe_costs=None):
        from sglang.kernels.ops.speculative.dspark.dspark_schedule import (
            ScheduleVerifyLensTopk,
        )
        from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout
        from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

        bs = len(confidence)
        if budget is None or probe_costs is not None:
            budgets = self._budgets(bs, graph_grid)
            if len(budgets) > 1:
                costs = probe_costs or self._costs(
                    bs, budgets, graph_grid, confidence.device
                )
                choice = best_budget(confidence, *costs).reshape(1)
                # Time the same selection and host sync during profiling, but
                # force the requested tier until the cost table is complete.
                if group.world_size > 1:
                    group.broadcast(choice, src=0)
                selected = budgets[int(choice.item())]
                if budget is None:
                    budget = selected
            else:
                budget = budgets[0]

        lens = ScheduleVerifyLensTopk.execute(
            confidence=confidence, budget=budget - bs, cfg=self.cfg
        )
        tp_sync.sync(SpecTpSyncSite.DSPARK_PLAN, lens)
        rows = target_rows(budget, graph_grid)
        key = (bs, budget, rows)
        if probe_costs is None and key not in self._logged:
            logger.info(
                "DFLY D-Cut bs=%d kept=%d/%d target_rows=%d",
                bs,
                budget,
                bs * self.width,
                rows,
            )
            self._logged.add(key)
        return RaggedVerifyLayout.from_verify_lens_device(
            verify_lens=lens, graph_num_tokens=rows
        )


def unpack_predictions(packed, candidates, layout):
    """Return dense predictions and stop the greedy chain at each kept prefix."""
    slots = torch.arange(candidates.size(1), device=candidates.device)
    lengths = layout.verify_lens[:, None]
    rows = layout.extend_start_loc[:, None] + slots
    predictions = packed.reshape(-1)[rows.clamp_max(packed.numel() - 1)]
    # Force the first unverified candidate to mismatch even if it happens
    # to be identical to the bonus predicted by the last retained row.
    return candidates.masked_fill(slots >= lengths, -1), predictions
