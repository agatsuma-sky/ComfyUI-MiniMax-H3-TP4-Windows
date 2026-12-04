"""Per-model integration with the ComfyUI v0.47 H3 DiT block replace API."""

import logging
import threading
import uuid
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import comfy.ldm.minimax.model as official
import comfy.model_management
import comfy_kitchen as kitchen
from comfy_kitchen.backends.eager.quantization import DTYPE_TO_CODE
from comfy.weight_adapter import LoRAAdapter

from .tp4 import CHUNK_ROWS, WORLD_SIZE, HostExchange, query_chunk_attention, split_lora, split_projection, swiglu


LOG = logging.getLogger(__name__)
DEVICES = tuple(torch.device("cuda", rank) for rank in range(WORLD_SIZE))
TARGETS = (("attn.qkv_proj", 3), ("attn.out_proj", 0), ("mlp.fc1", 2), ("mlp.fc2", 0))
ROW_INPUT_SCALE = 64.0


@dataclass
class ActiveSample:
    exchange: HostExchange
    shards: list
    block_calls: list
    counts: list
    qkv_events: list
    fallback_devices: set = field(default_factory=set)


class ReplacedProjection(torch.nn.Module):
    def forward(self, *args, **kwargs):
        raise RuntimeError("H3 TP4 projection invoked outside its tensor-parallel block")


def lora_shards(adapter, strength, groups, shape):
    if not isinstance(adapter, LoRAAdapter):
        raise ValueError("H3 TP4 projections require standard LoRA weights")
    up, down, alpha, mid, dora, reshape = adapter.weights
    if mid is not None or dora is not None or reshape is not None:
        raise ValueError("H3 TP4 projections support two-factor LoRA")
    down, up = down.flatten(1).float(), up.flatten(1).float()
    if (up.shape[0], down.shape[1]) != tuple(shape) or up.shape[1] != down.shape[0]:
        raise ValueError(f"LoRA factors do not match projection shape {tuple(shape)}")
    gain = strength if alpha is None else strength * float(alpha) / down.shape[0]
    return split_lora(down * gain, up, output_groups=groups)


def extract_block(block, index, adapter_patches, strength):
    if block.attn.heads % WORLD_SIZE:
        raise ValueError(f"Block {index} has {block.attn.heads} heads, which cannot be split four ways")
    projections = []
    adapters = []
    for path, groups in TARGETS:
        layer = block.get_submodule(path)
        weight = layer.weight
        params = getattr(weight, "_params", None)
        if (layer.bias is not None or getattr(layer, "quant_format", None) != "int8_tensorwise"
                or not getattr(params, "convrot", False) or params.tiled or params.transposed):
            raise ValueError(f"blocks.{index}.{path} requires an unbiased row-major INT8 ConvRot weight")
        if weight.device.type != "cpu":
            raise RuntimeError(f"blocks.{index}.{path} must initially load on CPU")
        projections.append(split_projection(weight._qdata, params.scale, params.convrot_groupsize,
                                            output_groups=groups))
        key = f"diffusion_model.blocks.{index}.{path}.weight"
        adapter = adapter_patches.pop(key, None)
        adapters.append((None,) * WORLD_SIZE if adapter is None else lora_shards(adapter, strength, groups, weight.shape))
        parent, name = path.rsplit(".", 1)
        setattr(block.get_submodule(parent), name, ReplacedProjection())
    return tuple(zip(*projections)), tuple(zip(*adapters))


def decode_weight(projection, dtype=torch.float16):
    return torch.ops.comfy_kitchen.dequantize_int8_convrot_weight_dtype(
        projection.weight, projection.scale, projection.group, DTYPE_TO_CODE[dtype]
    )


def project(x, matrix, adapter):
    result = F.linear(x, matrix)
    if adapter is not None:
        down, up = adapter
        delta = F.linear(F.linear(x.float(), down), up)
        result = (result.float() + delta).to(result.dtype)
    return result


def attention_dispatch(q, k, v, fallback_devices):
    params = torch.backends.cuda.SDPAParams(q, k, v, None, 0.0, False, False)
    if torch.backends.cuda.can_use_efficient_attention(params):
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            return F.scaled_dot_product_attention(q, k, v)
    if q.device not in fallback_devices:
        LOG.info("H3 TP4 using query-chunked math SDPA on %s", q.device)
        fallback_devices.add(q.device)
    with sdpa_kernel(SDPBackend.MATH):
        return query_chunk_attention(q, k, v)


class H3TensorParallel4:
    def __init__(self, blocks, adapter_patches, strength):
        self.blocks = blocks
        self.cpu_blocks = [extract_block(block, i, adapter_patches, strength) for i, block in enumerate(blocks)]
        self.lock = threading.Lock()
        self.active = None

    def sample(self, executor, *args, **kwargs):
        with self.lock:
            sample_id = uuid.uuid4().hex[:12]
            streams = tuple(torch.cuda.Stream(device=device) for device in DEVICES)
            exchange = HostExchange(streams)
            counts = [[0, 0, 0, 0] for _ in DEVICES]
            qkv_events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in DEVICES]
            gpu_blocks = []
            try:
                for rank, device in enumerate(DEVICES):
                    bytes_required = sum(
                        sum(p.weight.nbytes + p.scale.nbytes for p in projections[rank])
                        + sum(t.nbytes for pair in adapters[rank] if pair is not None for t in pair)
                        for projections, adapters in self.cpu_blocks
                    )
                    LOG.info("H3 TP4 sample %s %s shard+LoRA storage=%.1f MiB (excludes activations, decoded weights and ComfyUI modules)",
                             sample_id, device, bytes_required / (1 << 20))
                    comfy.model_management.free_memory(bytes_required + (2 << 30), device)
                for projections, adapters in self.cpu_blocks:
                    rank_blocks = []
                    for rank, stream in enumerate(streams):
                        # Shards are allocated and consumed on the same stream,
                        # including when sampling exits with pending CUDA work.
                        with torch.cuda.stream(stream):
                            weights = tuple(p.to(stream.device) for p in projections[rank])
                            loras = tuple(None if pair is None else tuple(t.to(stream.device) for t in pair)
                                          for pair in adapters[rank])
                            rank_blocks.append((weights, loras))
                    gpu_blocks.append(tuple(rank_blocks))
                active = ActiveSample(exchange, gpu_blocks, [0] * len(self.blocks), counts, qkv_events)
                self.active = active
                LOG.info("H3 TP4 sample %s started, DiT blocks=%d, devices=%s", sample_id, len(self.blocks), DEVICES)
                output = executor(*args, **kwargs)
                for stream in streams:
                    stream.synchronize()
                forwards = active.block_calls[0]
                if not forwards or any(calls != forwards for calls in active.block_calls[1:]):
                    raise RuntimeError("H3 TP4 sampling did not execute every DiT block on its parallel path")
                if not all(counts[0]) or any(rank_counts != counts[0] for rank_counts in counts[1:]):
                    raise RuntimeError("H3 TP4 sampling did not execute all four projection types on every GPU")
                qkv_ms = [round(start.elapsed_time(stop), 3) for start, stop in qkv_events]
                LOG.info("H3 TP4 sample %s complete, DiT forwards=%d, per-GPU QKV/out/FC1/FC2 calls=%s, first QKV CUDA ms=%s",
                         sample_id, forwards, counts, qkv_ms)
                return output
            finally:
                self.active = None
                gpu_blocks.clear()

    def block(self, index, args, extra):
        active = self.active
        if active is None or args.get("attention") is not None:
            raise RuntimeError("H3 TP4 requires its sampler wrapper and dense H3 attention")
        x = args["img"]
        if x.device != DEVICES[0] or x.ndim != 2:
            raise RuntimeError("H3 TP4 requires packed H3 tokens on cuda:0")
        block = self.blocks[index]
        exchange = active.exchange
        shards = active.shards[index]
        counts = active.counts
        segments = args["mod_segments"]
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = block.adaln_proj(args["t_emb"])
        residual = x.float()
        h = official._mod_scale_shift(block.norm1(residual), shift_a, scale_a, segments)
        attended = self.attention(block, shards, h, args["rope_freqs"], active)
        del h
        outputs = self.row_stage(shards, exchange, counts, attended=attended)
        del attended
        official._mod_gate(residual, gate_a, outputs, segments)
        del outputs
        h = official._mod_scale_shift(block.norm2(residual), shift_m, scale_m, segments)
        outputs = self.row_stage(shards, exchange, counts, activation=h)
        del h
        residual = official._mod_gate(residual, gate_m, outputs, segments)
        if index == len(self.blocks) - 1 and not torch.isfinite(residual).all().item():
            raise RuntimeError("H3 TP4 produced non-finite DiT residuals")
        active.block_calls[index] += 1
        return {"img": residual}

    def attention(self, block, shards, h, rope, active):
        attn = block.attn
        exchange = active.exchange
        heads = attn.heads // WORLD_SIZE
        head_dim = attn.head_dim
        rope_copies = exchange.broadcast(rope.to(torch.float16))
        q_weights = exchange.broadcast(attn.q_norm.weight.float().to(h.device))
        k_weights = exchange.broadcast(attn.k_norm.weight.float().to(h.device))
        packed = []
        matrices = []
        for rank, stream in enumerate(exchange.streams):
            with torch.cuda.stream(stream):
                packed.append(torch.empty((len(h), 3 * heads * head_dim), device=stream.device, dtype=torch.float16))
                matrices.append(decode_weight(shards[rank][0][0]))
        for begin in range(0, len(h), CHUNK_ROWS):
            end = min(begin + CHUNK_ROWS, len(h))
            activations = exchange.broadcast(h[begin:end].half())
            for rank, stream in enumerate(exchange.streams):
                with torch.cuda.stream(stream):
                    first = active.counts[rank][0] == 0
                    if first:
                        active.qkv_events[rank][0].record(stream)
                    projected = project(activations[rank], matrices[rank], shards[rank][1][0])
                    if first:
                        active.qkv_events[rank][1].record(stream)
                    packed[rank][begin:end].copy_(projected)
                    active.counts[rank][0] += 1
        del matrices
        outputs = []
        for rank, stream in enumerate(exchange.streams):
            with torch.cuda.stream(stream):
                q, k, v = packed[rank].view(1, len(h), 3, heads, head_dim).unbind(dim=2)
                device_rope = rope_copies[rank]
                kitchen.rms_rope_split_half_(
                    q, k, device_rope, q_weights[rank], k_weights[rank],
                    epsilon=attn.q_norm.eps, rot_dim=device_rope.shape[-3] * 2,
                )
                out = attention_dispatch(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), active.fallback_devices)
                outputs.append(out.transpose(1, 2).reshape(len(h), heads * head_dim))
        return outputs

    def row_stage(self, shards, exchange, counts, *, attended=None, activation=None):
        is_mlp = activation is not None
        rows = len(activation if is_mlp else attended[0])
        matrices = []
        indices = (2, 3) if is_mlp else (1,)
        # The two MLP projections surround a SwiGLU product that amplifies FP16 rounding.
        dtype = torch.float32 if is_mlp else torch.float16
        for rank, stream in enumerate(exchange.streams):
            with torch.cuda.stream(stream):
                matrices.append(tuple(decode_weight(shards[rank][0][i], dtype) for i in indices))
        width = matrices[0][-1].shape[0]
        result = torch.empty((rows, width), device=DEVICES[0], dtype=torch.float32)
        for begin in range(0, rows, CHUNK_ROWS):
            end = min(begin + CHUNK_ROWS, rows)
            activations = exchange.broadcast(activation[begin:end]) if is_mlp else None
            partials = []
            for rank, stream in enumerate(exchange.streams):
                with torch.cuda.stream(stream):
                    adapters = shards[rank][1]
                    if is_mlp:
                        projected = project(activations[rank], matrices[rank][0], adapters[2])
                        local = swiglu(projected)
                        partial = project(local, matrices[rank][1], adapters[3])
                        counts[rank][2] += 1
                        counts[rank][3] += 1
                    else:
                        local = attended[rank][begin:end] / ROW_INPUT_SCALE
                        partial = project(local, matrices[rank][0], adapters[1])
                        counts[rank][1] += 1
                    partials.append(partial)
            summed = exchange.sum_to_primary(partials)
            if not is_mlp:
                summed.mul_(ROW_INPUT_SCALE)
            result[begin:end].copy_(summed)
        return result
