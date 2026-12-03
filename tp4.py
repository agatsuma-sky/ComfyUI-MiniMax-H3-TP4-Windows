"""H3 DiT projection sharding and synchronous host collectives."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


WORLD_SIZE = 4
CHUNK_ROWS = 1024


@dataclass(frozen=True)
class Projection:
    weight: torch.Tensor
    scale: torch.Tensor
    group: int

    def to(self, device):
        return Projection(self.weight.to(device), self.scale.to(device), self.group)


def split_projection(weight, scale, group, *, output_groups=0):
    """Keep complete Hadamard groups and preserve checkpoint row scales."""
    if weight.ndim != 2 or weight.dtype != torch.int8:
        raise ValueError("TP4 expects a two-dimensional INT8 weight")
    rows, cols = weight.shape
    if group not in (16, 64, 256) or cols % group:
        raise ValueError(f"Invalid ConvRot group {group} for {cols} columns")
    if not scale.is_floating_point() or scale.numel() not in (1, rows):
        raise ValueError("TP4 expects one floating-point scale per weight or output row")
    scale = scale.reshape(-1)
    if output_groups:
        if rows % (output_groups * WORLD_SIZE):
            raise ValueError("Packed projection rows cannot be split evenly across ranks")
        packed_weight = weight.reshape(output_groups, rows // output_groups, cols)
        weights = [part.reshape(-1, cols) for part in packed_weight.chunk(WORLD_SIZE, dim=1)]
        scales = [scale] * WORLD_SIZE
        if scale.numel() == rows:
            scales = [part.reshape(-1) for part in scale.reshape(output_groups, -1).chunk(WORLD_SIZE, dim=1)]
    else:
        if cols % (WORLD_SIZE * group):
            raise ValueError("TP4 input slice would cross a ConvRot group boundary")
        weights = weight.chunk(WORLD_SIZE, dim=1)
        scales = [scale] * WORLD_SIZE
    # Kitchen's eager decoder broadcasts scales across the input columns.
    return tuple(Projection(w.contiguous().clone(), s.reshape(-1, 1).contiguous().clone(), group)
                 for w, s in zip(weights, scales))


class HostExchange:
    def __init__(self, streams):
        self.streams = tuple(streams)
        self.devices = tuple(stream.device for stream in streams)

    def broadcast(self, tensor):
        # Producer work may be pending on ComfyUI's current stream.
        host = torch.empty_like(tensor, device="cpu", pin_memory=True)
        host.copy_(tensor, non_blocking=True)
        torch.cuda.current_stream(tensor.device).synchronize()
        copies = []
        for device, stream in zip(self.devices, self.streams):
            with torch.cuda.stream(stream):
                copies.append(host.to(device, non_blocking=True))
        # Pinned allocation reuse is deferred by PyTorch until each H2D completes.
        return copies

    def sum_to_primary(self, partials):
        host_parts = []
        for stream, part in zip(self.streams, partials):
            with torch.cuda.stream(stream):
                host = torch.empty_like(part, device="cpu", pin_memory=True)
                host.copy_(part, non_blocking=True)
                host_parts.append(host)
        for stream in self.streams:
            stream.synchronize()
        result = torch.empty_like(host_parts[0], dtype=torch.float32, pin_memory=True)
        result.copy_(host_parts[0])
        for part in host_parts[1:]:
            result.add_(part)
        return result.to(self.devices[0], non_blocking=True)


def swiglu(packed):
    gate, up = packed.chunk(2, dim=-1)
    # FP32 intermediate protects the gated product before scaling down to FP16.
    return F.silu(gate.float()) * up.float()


def query_chunk_attention(q, k, v, score_budget_bytes=64 << 20):
    """Full-key attention with bounded FP32 score storage per query tile."""
    q_rows = q.shape[-2]
    bytes_per_query = q.shape[0] * q.shape[1] * k.shape[-2] * 4
    chunk_rows = max(1, score_budget_bytes // bytes_per_query)
    if chunk_rows >= q_rows:
        return F.scaled_dot_product_attention(q, k, v)
    result = torch.empty_like(q)
    for start in range(0, q_rows, chunk_rows):
        rows = slice(start, start + chunk_rows)
        result[..., rows, :] = F.scaled_dot_product_attention(q[..., rows, :], k, v)
    return result


def split_lora(down, up, *, output_groups=0):
    """Shard the factor touching the same axis as the corresponding base weight."""
    if output_groups:
        pieces = up.reshape(output_groups, -1, up.shape[1]).chunk(WORLD_SIZE, dim=1)
        return tuple((down, piece.reshape(-1, up.shape[1])) for piece in pieces)
    return tuple((piece, up) for piece in down.chunk(WORLD_SIZE, dim=1))
