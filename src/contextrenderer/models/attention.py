"""Segment attention. Adapted from SolarRenderer under Apache-2.0, with PyTorch SDPA dispatch."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class H3SegmentPlan:
    segments: tuple[tuple[int, int, tuple[tuple[int, int], ...]], ...]
    sequence_length: int

    def __post_init__(self) -> None:
        end = 0
        for start, stop, spans in self.segments:
            if start != end or stop <= start:
                raise ValueError("segments must tile the document in order")
            if not spans:
                raise ValueError(f"segment [{start}, {stop}) sees nothing")
            for a, b in spans:
                if not (0 <= a < b <= self.sequence_length):
                    raise ValueError(f"key span {(a, b)} outside the document")
            end = stop
        if end != self.sequence_length:
            raise ValueError("segments must cover the whole document")


def merge_spans(spans: list[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    out: list[list[int]] = []
    for start, stop in sorted(s for s in spans if s[1] > s[0]):
        if out and start <= out[-1][1]:
            out[-1][1] = max(out[-1][1], stop)
        else:
            out.append([start, stop])
    return tuple((a, b) for a, b in out)


def _attend(query, keys, values):
    return torch.nn.functional.scaled_dot_product_attention(
        query.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2)
    ).transpose(1, 2)


def segment_attention(query: Any, key: Any, value: Any, plan: H3SegmentPlan) -> Any:
    if int(query.shape[1]) != plan.sequence_length:
        raise ValueError(f"segment plan covers {plan.sequence_length} rows, attention got {query.shape[1]}")
    outputs = []
    for start, stop, spans in plan.segments:
        keys = torch.cat([key[:, a:b] for a, b in spans], dim=1)
        values = torch.cat([value[:, a:b] for a, b in spans], dim=1)
        outputs.append(_attend(query[:, start:stop], keys, values))
    return torch.cat(outputs, dim=1)
