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
    @torch.inference_mode()
    def test_dit_block_matches_dequantized_official_block(self):
        import comfy.cli_args

        comfy.cli_args.args.cpu = True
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
        base = model.DiTBlock(64, 4, 16, 64, 32, 1e-5, 1e-5, dtype=torch.float32,
                              device="cpu", operations=comfy.ops.disable_weight_init)
        base.requires_grad_(False).eval()
        for name, parameter in base.named_parameters():
            if parameter.ndim == 1 and "norm" in name:
                parameter.fill_(1.0)
            else:
                parameter.uniform_(-0.2, 0.2, generator=rng)
        block = deepcopy(base)
        patches = {}
        for path, _ in h3.TARGETS:
            module = block.get_submodule(path)
            weight = module.weight
            rows, cols = weight.shape
            codes = torch.randint(-16, 17, weight.shape, dtype=torch.int8, generator=rng)
            scale = torch.rand(rows, 1, generator=rng) * 0.02
            params = TensorWiseINT8Layout.Params(scale=scale, orig_dtype=weight.dtype,
                                                 orig_shape=weight.shape, convrot=True, convrot_groupsize=16)
            module.quant_format = "int8_tensorwise"
            module.weight = torch.nn.Parameter(QuantizedTensor(codes, "TensorWiseINT8Layout", params), False)
            down = torch.randn(3, cols, generator=rng) * 0.1
            up = torch.randn(rows, 3, generator=rng) * 0.1
            patches[f"diffusion_model.blocks.0.{path}.weight"] = LoRAAdapter(set(), (up, down, 1.5, None, None, None))
            base.get_submodule(path).weight.copy_(reference_decode(codes, scale, 16) + up @ down * 0.5)

        tp = h3.H3TensorParallel4([block], patches, 1.0)
        self.assertFalse(patches)
        x = torch.randn(13, 64, generator=rng)
        t = torch.randn(1, 32, generator=rng)
        segments = [(0, 7, 0), (7, 13, torch.tensor([0, 1, 2, 0, 1, 2]))]
        angles = torch.randn(13, 4, generator=rng)
        rope = model.rope_rotation_table(torch.cat((angles, angles), -1), x.dtype)
        expected = base(x.clone(), t, segments, rope)

        counts = [[0] * 4 for _ in range(4)]
        event = SimpleNamespace(record=lambda stream: None)
        tp.active = h3.ActiveSample(CpuExchange(), [tuple(zip(*tp.cpu_blocks[0]))], [0], counts, [(event, event)] * 4)
        with patch.object(h3, "DEVICES", (torch.device("cpu"),) * 4), patch.object(torch.cuda, "stream", nullcontext):
            actual = tp.block(0, {"img": x, "t_emb": t, "mod_segments": segments, "rope_freqs": rope}, {})["img"]
        self.assertEqual(counts, [[1, 1, 1, 1]] * 4)
        self.assertEqual(tp.active.block_calls, [1])
        torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.002)
