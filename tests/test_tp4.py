import argparse
import unittest

import torch
import torch.nn.functional as F

from tp4 import HostExchange, query_chunk_attention, split_lora, split_projection, swiglu


def hadamard(size):
    # The regular ConvRot basis has uniform row sums. Its negative entry in
    # each 4-wide row is on the anti-diagonal.
    base = torch.ones(4, 4) - 2 * torch.eye(4).flip(1)
    matrix = base
    while matrix.shape[0] < size:
        matrix = torch.kron(matrix, base)
    return matrix / size**0.5


def reference_decode(weight, scale, group):
    rows, cols = weight.shape
    dequantized = weight.float() * scale.reshape(-1, 1)
    return (dequantized.reshape(rows, -1, group) @ hadamard(group)).reshape(rows, cols)


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(2026)

    def projection(self, rows, cols):
        return (torch.randint(-20, 21, (rows, cols), generator=self.rng, dtype=torch.int8),
                torch.rand(rows, generator=self.rng) * 0.02)

    def packed_projection(self, x, weight, scale, groups):
        group = 16
        values = [F.linear(x, reference_decode(p.weight, p.scale, group))
                  for p in split_projection(weight, scale, group, output_groups=groups)]
        reference = F.linear(x, reference_decode(weight, scale, group))
        rebuilt = torch.cat([torch.cat(parts, dim=-1) for parts in zip(*(v.chunk(groups, -1) for v in values))], -1)
        torch.testing.assert_close(rebuilt, reference)
        return values

    def test_qkv_packing_and_per_row_scales(self):
        weights, scales = self.projection(3 * 64, 64)
        x = torch.randn(13, 64, generator=self.rng)
        self.packed_projection(x, weights, scales, 3)
        self.packed_projection(x, weights, scales[:1], 3)

    def test_swiglu_then_row_parallel_sum(self):
        x = torch.randn(11, 64, generator=self.rng)
        fc1, s1 = self.projection(128, 64)
        fc2, s2 = self.projection(32, 64)
        intermediates = self.packed_projection(x, fc1, s1, 2)
        shards = split_projection(fc2, s2, 16)
        result = sum(F.linear(swiglu(h), reference_decode(p.weight, p.scale, 16)) for h, p in zip(intermediates, shards))
        ref = F.linear(swiglu(F.linear(x, reference_decode(fc1, s1, 16))), reference_decode(fc2, s2, 16))
        torch.testing.assert_close(result, ref, atol=2e-5, rtol=2e-5)

    def test_rejects_cutting_rotation_groups(self):
        weight, scale = self.projection(64, 112)
        with self.assertRaisesRegex(ValueError, "group boundary"):
            split_projection(weight, scale, 16)

    def test_lora_factor_axes(self):
        x = torch.randn(10, 64, generator=self.rng)
        down = torch.randn(4, 64, generator=self.rng)
        up = torch.randn(96, 4, generator=self.rng)
        ref = F.linear(F.linear(x, down), up)
        column_partials = [F.linear(F.linear(x, a), b) for a, b in split_lora(down, up, output_groups=3)]
        output = torch.cat([torch.cat(parts, -1) for parts in zip(*(p.chunk(3, -1) for p in column_partials))], -1)
        torch.testing.assert_close(output, ref)
        output = sum(F.linear(F.linear(piece, a), b) for piece, (a, b) in zip(x.chunk(4, -1), split_lora(down, up)))
        torch.testing.assert_close(output, ref, atol=1e-5, rtol=1e-5)

    def test_query_chunking_preserves_full_attention(self):
        q = torch.randn(1, 12, 37, 16, generator=self.rng)
        k = torch.randn(1, 12, 41, 16, generator=self.rng)
        v = torch.randn(1, 12, 41, 16, generator=self.rng)
        full = F.scaled_dot_product_attention(q, k, v)
        shards = [query_chunk_attention(*tensors, score_budget_bytes=11000)
                  for tensors in zip(q.chunk(4, 1), k.chunk(4, 1), v.chunk(4, 1))]
        torch.testing.assert_close(torch.cat(shards, 1), full)


def cuda_smoke():
    from comfy_kitchen.backends.eager.quantization import DTYPE_TO_CODE
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if (torch.cuda.device_count() != 4 or torch.cuda.get_allocator_backend() != "native"
            or any(torch.cuda.get_device_capability(rank) != (7, 5) for rank in range(4))):
        raise RuntimeError("CUDA smoke test requires four SM 7.5 GPUs and the native allocator")
    streams = [torch.cuda.Stream(device=i) for i in range(4)]
    exchange = HostExchange(streams)
    rng = torch.Generator().manual_seed(2026)
    x = torch.randn(109, 1024, generator=rng).half()
    q = torch.randint(-10, 11, (1024, 1024), generator=rng, dtype=torch.int8)
    scales = torch.rand(1024, generator=rng) * 0.02
    shards = split_projection(q, scales, 256)
    copies = exchange.broadcast(x.to("cuda:0"))
    partials = []
    for rank, stream in enumerate(streams):
        with torch.cuda.stream(stream):
            p = shards[rank].to(stream.device)
            weight = torch.ops.comfy_kitchen.dequantize_int8_convrot_weight_dtype(
                p.weight, p.scale, p.group, DTYPE_TO_CODE[torch.float16]
            )
            partials.append(F.linear(copies[rank].chunk(4, dim=-1)[rank], weight))
            torch.testing.assert_close(weight.cpu().float(), reference_decode(shards[rank].weight, scales, 256), atol=2e-4, rtol=2e-3)
            qkv = torch.randn((1, 14, 109, 128), device=stream.device, dtype=torch.float16)
            with sdpa_kernel(SDPBackend.MATH):
                attended = query_chunk_attention(qkv, qkv, qkv, score_budget_bytes=1 << 16)
            qkv_ref = qkv.cpu().float()
            reference_attended = F.scaled_dot_product_attention(qkv_ref, qkv_ref, qkv_ref)
            torch.testing.assert_close(attended.cpu().float(), reference_attended, atol=0.004, rtol=0.004)
            params = torch.backends.cuda.SDPAParams(qkv, qkv, qkv, None, 0.0, False, False)
            if torch.backends.cuda.can_use_efficient_attention(params):
                with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                    attended = F.scaled_dot_product_attention(qkv, qkv, qkv)
                torch.testing.assert_close(attended.cpu().float(), reference_attended, atol=0.004, rtol=0.004)
    summed = exchange.sum_to_primary(partials).cpu()
    reference = F.linear(x.float(), reference_decode(q, scales, 256))
    torch.testing.assert_close(summed, reference, atol=0.02, rtol=0.02)
    print("H3 TP4 CUDA smoke passed: ConvRot FP16 GEMM, dense SDPA and FP32 host SUM on cuda:0-3")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    options = parser.parse_args()
    result = unittest.main(argv=[__file__], exit=False)
    if not result.result.wasSuccessful():
        raise SystemExit(1)
    if options.cuda:
        cuda_smoke()
