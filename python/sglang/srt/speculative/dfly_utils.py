from collections.abc import Callable
from dataclasses import dataclass

import torch


@dataclass
class DFlyPDSeed:
    hidden: torch.Tensor
    token_positions: torch.Tensor
    batch_to_seed_row: dict[int, int]

    def map_device_tensors(
        self, convert: Callable[[torch.Tensor], torch.Tensor]
    ) -> None:
        self.hidden = convert(self.hidden)
        self.token_positions = convert(self.token_positions)


def dfly_topk_to_token_positions(
    request_slots: torch.Tensor, topk: torch.Tensor
) -> torch.Tensor:
    """Convert physical KPool selections to positions in one prompt."""
    if request_slots.numel() == 0:
        return torch.full_like(topk, -1)
    sorted_slots, positions = request_slots.sort()
    search = torch.searchsorted(sorted_slots, topk.contiguous()).clamp_max(
        request_slots.numel() - 1
    )
    valid = (topk > 0) & (sorted_slots[search] == topk)
    return positions[search].to(torch.int32).masked_fill(~valid, -1)


def dfly_topk_to_local_slots(
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    token_positions: torch.Tensor,
) -> torch.Tensor:
    """Resolve a validated PD seed to decode-local slots, retaining padding."""
    positions = token_positions.clamp_min(0).to(torch.int64)
    slots = req_to_token[req_pool_indices[:, None], positions]
    return slots.to(torch.int32).masked_fill((token_positions < 0) | (slots <= 0), -1)


def has_valid_dfly_pd_positions(
    positions: torch.Tensor | None, *, num_layers: int, width: int, seq_len: int
) -> bool:
    if positions is None or positions.shape != (num_layers * width,):
        return False
    positions = positions.view(num_layers, width)
    valid = (positions >= -1) & (positions < seq_len)
    return bool(valid.all() & (positions >= 0).any(dim=1).all())


class DFlyRequestState:
    """Per-request persistent state carried between target forwards for DFly2.

    Stores:
      - ``hidden``: post-final-norm target hidden state at each request's last
        accepted token (``[pool_size, hidden_size]``).
      - ``topk``: per-draft-layer target sparse-indexer top-k pool slots
        captured at each request's last accepted token
        (``[num_layers, pool_size, target_topk]`` int32, ``-1`` padded).
    """

    def __init__(
        self,
        *,
        pool_size: int,
        hidden_size: int,
        num_layers: int,
        target_topk: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.hidden = torch.zeros((pool_size, hidden_size), dtype=dtype, device=device)
        self.topk = torch.full(
            (num_layers, pool_size, target_topk), -1, dtype=torch.int32, device=device
        )

    def write(
        self,
        *,
        req_pool_indices: torch.Tensor,
        hidden: torch.Tensor,
        topk: torch.Tensor,
    ) -> None:
        self.hidden[req_pool_indices] = hidden
        self.topk[:, req_pool_indices] = topk
