[CmdletBinding()]
param(
    [string]$ComfyRoot = 'D:\MiniMax-H3\ComfyUI',
    [string]$Python = 'D:\MiniMax-H3\.venv\Scripts\python.exe',
    [switch]$IncludeTurbo
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath $ComfyRoot).Path
if (!(Test-Path -LiteralPath (Join-Path $root 'main.py') -PathType Leaf)) {
    throw "Expected a ComfyUI installation at $root"
}
$pythonExe = (Resolve-Path -LiteralPath $Python).Path
$hf = Join-Path (Split-Path $pythonExe -Parent) 'hf.exe'
if (!(Test-Path -LiteralPath $hf -PathType Leaf)) { throw "Install huggingface_hub with '$pythonExe -m pip install huggingface_hub' first." }

$files = @(
    'diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors',
    'text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors',
    'vae/minimax_h3_video_vae_int8_convrot.safetensors',
    'vae/minimax_h3_audio_vae_fp32.safetensors'
)
if ($IncludeTurbo) { $files += 'loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors' }
$models = Join-Path $root 'models'
& $hf download Comfy-Org/MiniMax-H3 @files --revision 4b53a35191437de05370da548e59aeabe2a5a09a --local-dir $models
if ($LASTEXITCODE -ne 0) { throw "Model download failed with exit code $LASTEXITCODE" }
foreach ($file in $files) { Get-Item -LiteralPath (Join-Path $models $file) | Select-Object FullName,Length }
