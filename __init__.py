"""ComfyUI custom node entry point."""


class UNETLoaderH3TensorParallel4:
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths

        return {
            "required": {"unet_name": (folder_paths.get_filename_list("diffusion_models"),)},
            "optional": {
                "lora_name": (["None", *folder_paths.get_filename_list("loras")],),
                "lora_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.01}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "loaders"

    def load(self, unet_name, lora_name="None", lora_strength=1.0):
        import torch

        import comfy.cli_args
        import comfy.lora
        import comfy.patcher_extension
        import comfy.sd
        import comfy.utils
        import folder_paths
        from comfy.ldm.minimax.model import MiniMaxH3Model

        from .h3 import DEVICES, H3TensorParallel4

        args = comfy.cli_args.args
        if (args.cuda_device != "all" or not args.disable_cuda_malloc
                or not args.disable_comfy_compiler or torch.cuda.get_allocator_backend() != "native"):
            raise RuntimeError("Start ComfyUI with --cuda-device all --disable-cuda-malloc --disable-comfy-compiler and the native allocator")
        if torch.cuda.device_count() != len(DEVICES) or any(torch.cuda.get_device_capability(d) != (7, 5) for d in DEVICES):
            raise RuntimeError("H3 TP4 expects exactly four visible CUDA devices with SM 7.5")

        path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        options = {"load_device": DEVICES[0], "offload_device": torch.device("cpu"), "dtype": torch.float32}
        model = comfy.sd.load_diffusion_model(path, model_options=options, disable_dynamic=True)
        # ComfyUI's generic reload factory would reconstruct an ordinary single-GPU model.
        model.cached_patcher_init = None
        diffusion = model.model.diffusion_model
        if type(diffusion) is not MiniMaxH3Model:
            raise ValueError("H3 TP4 requires a MiniMax H3 video diffusion checkpoint")

        patches = {}
        if lora_name != "None" and lora_strength != 0:
            lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
            weights = comfy.utils.load_torch_file(lora_path, safe_load=True)
            key_map = comfy.lora.model_lora_keys_unet(model.model, {})
            patches = comfy.lora.load_lora(weights, key_map)
            if not patches:
                raise ValueError(f"LoRA {lora_name} has no supported MiniMax H3 keys")

        initial_keys = set(patches)
        tp = H3TensorParallel4(diffusion.blocks, patches, lora_strength)
        if initial_keys and initial_keys == patches.keys():
            raise ValueError(f"LoRA {lora_name} did not match any TP4 DiT projection")
        applied = set(model.add_patches(patches, lora_strength)) if patches else set()
        if applied != patches.keys():
            raise ValueError(f"Unsupported H3 LoRA targets: {set(patches) - applied}")
        model.size = comfy.model_management.module_size(model.model)
        for index in range(len(diffusion.blocks)):
            model.set_model_patch_replace(lambda block_args, extra, i=index: tp.block(i, block_args, extra),
                                          "dit", "double_block", index)
        model.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, "h3_tp4", tp.sample)
        return (model,)


NODE_CLASS_MAPPINGS = {"UNETLoaderH3TensorParallel4": UNETLoaderH3TensorParallel4}
NODE_DISPLAY_NAME_MAPPINGS = {"UNETLoaderH3TensorParallel4": "Load MiniMax H3 Tensor Parallel (4 GPUs)"}
