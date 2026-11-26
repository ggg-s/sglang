"""Split prefill over the native Ascend PD transport."""

import hashlib
import json
import os

from . import qwen_split_prefill as split
from .pre_layerwise import Controller


class AscendSplitController:
    split_prefill_ascend = True
    pd_remote = False
    agree = Controller.agree

    def __init__(self, scheduler, parallel):
        self.scheduler = scheduler
        self.rank = parallel.attn_tp_rank
        self.tp_size = parallel.attn_tp_size
        self.split_vote_size = self.tp_size
        self.split_vote_group = scheduler.attn_tp_cpu_group
        self.pool = scheduler.token_to_kv_pool_allocator.get_kvcache()
        self.dsv4_split_schema = None


def scheduler_init(original, scheduler, *args, **kwargs):
    from sglang.srt.plugins.hook_registry import HookRegistry
    from sglang.srt.runtime_context import (
        get_device,
        get_disagg,
        get_exec,
        get_memory,
        get_parallel,
        get_schedule,
        get_spec,
    )

    from .hooks import ASCEND_SPLIT_HOOKS

    missing = ASCEND_SPLIT_HOOKS.keys() - HookRegistry._patched
    if missing:
        raise RuntimeError(f"Ascend split hooks were not applied: {sorted(missing)}")
    disagg = get_disagg()
    parallel = get_parallel()
    memory = get_memory()
    if (
        get_device().device != "npu"
        or disagg.disaggregation_mode not in ("prefill", "decode")
        or disagg.disaggregation_transfer_backend != "ascend"
        or disagg.enable_pd_role_switch
        or os.environ.get("HANDOFF_PRE_LAYERWISE", "remote") != "remote"
        or os.environ.get("HANDOFF_EXPERIMENTAL_PD_REMOTE", "0") != "0"
    ):
        raise RuntimeError("Ascend split requires native Ascend PD in split-only mode")
    if (
        parallel.pp_size != 1
        or parallel.dp_size != 1
        or parallel.attn_cp_size != 1
        or parallel.attn_dp_enabled
        or parallel.dcp_enabled
        or get_spec().speculative_algorithm is not None
    ):
        raise RuntimeError(
            "Ascend split currently requires plain TP without speculation"
        )
    if (
        memory.enable_hierarchical_cache
        or memory.enable_unified_memory
        or get_exec().overlap.enable_two_batch_overlap
        or get_schedule().enable_mixed_chunk
    ):
        raise RuntimeError(
            "Ascend split requires device KV and unmixed prefill batches"
        )
    original(scheduler, *args, **kwargs)
    controller = AscendSplitController(scheduler, parallel)
    runner = scheduler.tp_worker.model_runner
    manager = (
        scheduler.disagg_prefill_bootstrap_queue.kv_manager
        if disagg.disaggregation_mode == "prefill"
        else scheduler.disagg_decode_prealloc_queue.kv_manager
    )
    if (
        manager.enable_staging
        or scheduler.enable_hisparse
        or scheduler.kv_checksum_computer is not None
    ):
        raise RuntimeError("Ascend split requires direct KV receive without checksums")
    configure_layout(controller, runner, manager)
    split.configure(controller)
    scheduler._pre_layerwise = runner._pre_layerwise = controller


def configure_layout(controller, runner, manager):
    from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMHATokenToKVPool

    pool = controller.pool
    args = manager.kv_args
    if type(pool) is NPUMHATokenToKVPool and not args.state_types:
        return

    from sglang.srt.disaggregation.ascend.conn import AscendStateType
    from sglang.srt.disaggregation.base.conn import StateType
    from sglang.srt.hardware_backend.npu.dsv4.dsv4_memory_pool import (
        DSV4NPUTokenToKVPool,
    )

    if type(pool) is not DSV4NPUTokenToKVPool:
        raise RuntimeError("Ascend split requires dense MHA or DeepSeek-V4 Flash KV")

    required = {StateType.SWA, StateType.DSV4_REQUEST_STATE, AscendStateType.DSV4_C128}
    states = set(args.state_types)
    ratios = args.mla_compression_ratios
    if (
        not {4, 128} <= set(ratios) <= {0, 4, 128}
        or len(states) != len(args.state_types)
        or states - {AscendStateType.DSV4_C4_STATE} != required
        or pool.request_window is not None
        or pool.page_size % 128
        or pool.swa_page_size != pool.page_size
        or not controller.scheduler.sliding_window_size
        or manager.kv_shard_size != 1
        or args.num_draft_entries
        or runner.prefill_attention_backend_str != "dsv4"
        or runner.decode_attention_backend_str != "dsv4"
    ):
        raise RuntimeError("Unsupported Ascend Flash split-prefill layout")

    # Describe the native layout without capacities, pointers or request slots.
    descriptor = (
        "ascend",
        ratios,
        pool.page_size,
        pool.c128_kv_pool.kernel_page_size,
        controller.scheduler.sliding_window_size,
        args.kv_item_lens,
        [kind.value for kind in args.state_types],
        args.state_item_lens,
    )
    controller.dsv4_split_schema = hashlib.sha256(
        json.dumps(descriptor, separators=(",", ":")).encode()
    ).hexdigest()
    controller.dsv4_split_c4_ring = AscendStateType.DSV4_C4_STATE in states
    controller.dsv4_split_c128_page_size = pool.c128_kv_pool.kernel_page_size


def prepare_dsv4_suffix(batch, req):
    """Rebuild the NPU writer's locations from the existing preallocated tables."""
    import torch

    from sglang.srt.model_executor.forward_batch_info import DSV4OutCacheLoc

    pool = batch.req_to_token_pool
    full = batch.out_cache_loc
    # The cut and all middle chunks are page aligned, so the fourth full
    # token of each group is the position of its C4 KV write.
    page = pool.c128_page_size
    positions = torch.arange(
        req.prefix_len // 128, req.extend_end // 128, device=full.device
    )
    pages = pool.req_to_c128_sidecar[req.kv.req_pool_idx, positions // page]
    batch.out_cache_loc_dsv4 = DSV4OutCacheLoc(
        out_full_loc=full,
        out_swa_loc=batch.token_to_kv_pool_allocator.translate_loc_from_full_to_swa(
            full
        ),
        out_c4_loc=full[3::4] // 4,
        out_c128_loc=pages.to(torch.int64) * page + positions % page,
    )


def remap_dsv4_states(peer, types, src, dst, c128_page_size):
    from sglang.srt.disaggregation.ascend.conn import AscendStateType
    from sglang.srt.mem_cache.deepseek_v4_compress_state import (
        c4_state_transfer_indices,
    )

    cut = peer._dsv4_split_cut
    position = types.index(AscendStateType.DSV4_C128)
    capacity = 128 * c128_page_size
    count = (cut + capacity - 1) // capacity
    if (
        src[position] is None
        or len(src[position]) != count
        or dst[position] is None
        or len(dst[position]) < count
        or any(page <= 0 for page in dst[position][:count])
    ):
        return False
    # The native C128 registration contains pages for the entire prompt.
    dst[position] = dst[position][:count]

    if AscendStateType.DSV4_C4_STATE in types:
        position = types.index(AscendStateType.DSV4_C4_STATE)
        slot, ring_size = peer._dsv4_split_c4_ring
        base = slot * ring_size
        native_rows = dst[position]
        if (
            native_rows is None
            or len(native_rows) < 4
            or any(not base <= row < base + ring_size for row in native_rows)
        ):
            return False
        dst[position] = c4_state_transfer_indices(slot, cut, ring_size=ring_size)
        if src[position] is None or len(src[position]) != len(dst[position]):
            return False
    return True


def release_kv(original, req, tree_cache, *, checkpoint):
    split.release_reservation(req)
    return original(req, tree_cache, checkpoint=checkpoint)
