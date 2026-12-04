"""Optional comparison against the installed ComfyUI DiT and Kitchen operators."""

from contextlib import nullcontext
from copy import deepcopy
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import torch

from tests.test_tp4 import reference_decode


class CpuExchange:
    streams = [SimpleNamespace(device=torch.device("cpu")) for _ in range(4)]

    @staticmethod
    def broadcast(tensor):
        return [tensor.clone() for _ in range(4)]

    @staticmethod
    def sum_to_primary(partials):
        return sum(part.float() for part in partials)


@unittest.skipUnless(find_spec("comfy") and find_spec("comfy_kitchen"), "requires ComfyUI on PYTHONPATH")
class ComfyBlockTest(unittest.TestCase):
    cuda = False

    @torch.inference_mode()
    def test_dit_block_matches_dequantized_official_block(self):
        if not self.cuda:
            with self.subTest(case="small CPU reference"):
                self.check_block(large=False)
        with self.subTest(case="server smoke-test dimensions"):
            self.check_block(large=True)

    def check_block(self, large):
        import comfy.cli_args

        comfy.cli_args.args.cpu = not self.cuda
        import comfy.ops
        from comfy.ldm.minimax import model
        from comfy.weight_adapter import LoRAAdapter
        from comfy_kitchen.tensor import QuantizedTensor, TensorWiseINT8Layout

        root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root.parent))
        try:
            h3 = import_module(f"{root.name}.h3")
        finally:
            sys.path.pop(0)
        rng = torch.Generator().manual_seed(2026)
        width, heads, head_dim, ffn, group, rows = ((768, 8, 128, 1024, 256, 1031) if large
                                                   else (64, 8, 16, 128, 16, 1031))
        base = model.DiTBlock(width, heads, head_dim, ffn, 32, 1e-5, 1e-5, dtype=torch.float32,
                              device="cpu", operations=comfy.ops.disable_weight_init)
        base.requires_grad_(False).eval()
        for name, parameter in base.named_parameters():
            if parameter.ndim == 1 and "norm" in name:
                parameter.fill_(1.0)
            else:
                parameter.uniform_(-0.2, 0.2, generator=rng)
                if large:
                    parameter.mul_(0.25)
        block = deepcopy(base)
        patches = {}
        for path, _ in h3.TARGETS:
            module = block.get_submodule(path)
            weight = module.weight
            out_features, in_features = weight.shape
            codes = torch.randint(-16, 17, weight.shape, dtype=torch.int8, generator=rng)
            scale = torch.rand(out_features, 1, generator=rng) * 0.02
            params = TensorWiseINT8Layout.Params(scale=scale, orig_dtype=weight.dtype,
                                                 orig_shape=weight.shape, convrot=True, convrot_groupsize=group)
            module.quant_format = "int8_tensorwise"
            module.weight = torch.nn.Parameter(QuantizedTensor(codes, "TensorWiseINT8Layout", params), False)
            down = torch.randn(3, in_features, generator=rng) * 0.1
            up = torch.randn(out_features, 3, generator=rng) * 0.1
            patches[f"diffusion_model.blocks.0.{path}.weight"] = LoRAAdapter(set(), (up, down, 1.5, None, None, None))
            base.get_submodule(path).weight.copy_(reference_decode(codes, scale, group) + up @ down * 0.5)

        tp = h3.H3TensorParallel4([block], patches, 1.0)
        self.assertFalse(patches)
        x = torch.randn(rows, width, generator=rng)
        t = torch.randn(1, 32, generator=rng)
        segments = [(0, 7, 0), (7, rows, torch.arange(rows - 7) % 3)]
        angles = torch.randn(rows, head_dim // 4, generator=rng)
        rope = model.rope_rotation_table(torch.cat((angles, angles), -1), x.dtype)
        if self.cuda:
            # Real streams, pinned collectives, ConvRot256, two projection chunks,
            # partial RoPE and online LoRA through the production sample wrapper.
            base.to("cuda:0")
            block.to("cuda:0")
            x, t, rope = (tensor.to("cuda:0") for tensor in (x, t, rope))
            segments[1] = (7, rows, segments[1][2].to("cuda:0"))
        forwards = 2 if large else 1
        expected = x.clone()
        for _ in range(forwards):
            expected = base(expected, t, segments, rope)

        def execute():
            result = x.clone()
            for _ in range(forwards):
                result = tp.block(0, {"img": result, "t_emb": t, "mod_segments": segments, "rope_freqs": rope}, {})["img"]
            self.assertEqual(tp.active.counts, [[2 * forwards] * 4] * 4)
            self.assertEqual(tp.active.block_calls, [forwards])
            return result

        if self.cuda:
            for _ in range(2):
                actual = tp.sample(execute)
                self.assertIsNone(tp.active)
                torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
            def interrupt():
                execute()
                raise RuntimeError("synthetic sampler interruption")
            with self.assertRaisesRegex(RuntimeError, "synthetic sampler interruption"):
                tp.sample(interrupt)
            self.assertIsNone(tp.active)
            torch.testing.assert_close(tp.sample(execute), expected, atol=0.02, rtol=0.02)
            return

        counts = [[0] * 4 for _ in range(4)]
        event = SimpleNamespace(record=lambda stream: None)
        tp.active = h3.ActiveSample(CpuExchange(), [tuple(zip(*tp.cpu_blocks[0]))], [0], counts, [(event, event)] * 4)
        with patch.object(h3, "DEVICES", (torch.device("cpu"),) * 4), patch.object(torch.cuda, "stream", nullcontext):
            actual = execute()
        tolerance = 0.02 if large else 0.004
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
        relative_rmse = (actual - expected).square().mean().sqrt() / expected.square().mean().sqrt()
        self.assertLess(relative_rmse.item(), 0.002)


if __name__ == "__main__":
    import argparse
    import logging

    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    options = parser.parse_args()
    if options.cuda:
        if not (find_spec("comfy") and find_spec("comfy_kitchen")):
            raise SystemExit("CUDA integration requires ComfyUI on PYTHONPATH and comfy-kitchen")
        if (torch.cuda.device_count() != 4 or torch.cuda.get_allocator_backend() != "native"
                or any(torch.cuda.get_device_capability(rank) != (7, 5) for rank in range(4))):
            raise SystemExit("CUDA integration requires exactly four SM 7.5 GPUs and the native allocator")
        ComfyBlockTest.cuda = True
        logging.basicConfig(level=logging.INFO)
    unittest.main(argv=[__file__], verbosity=2)
