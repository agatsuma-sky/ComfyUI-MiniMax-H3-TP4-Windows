[CmdletBinding()]
param(
    [string]$ComfyRoot = 'D:\MiniMax-H3\ComfyUI',
    [string]$Python = 'D:\MiniMax-H3\.venv\Scripts\python.exe',
    [switch]$SmokeTest,
    [switch]$TP4Only,
    [System.Net.IPAddress]$ListenAddress = '127.0.0.1',
    [ValidateRange(1, 65535)][int]$Port = 8188
)

$ErrorActionPreference = 'Stop'
$pythonExe = (Resolve-Path -LiteralPath $Python).Path
$comfyEntry = Join-Path $ComfyRoot 'main.py'
if (!(Test-Path -LiteralPath $comfyEntry -PathType Leaf)) { throw "ComfyUI main.py is missing from $ComfyRoot" }

$env:PYTORCH_ALLOC_CONF = 'backend:native'
$env:PYTORCH_CUDA_ALLOC_CONF = 'backend:native'
if ($SmokeTest) {
    $previousPythonPath = $env:PYTHONPATH
    $env:PYTHONPATH = if ($previousPythonPath) { "$ComfyRoot;$previousPythonPath" } else { $ComfyRoot }
    Push-Location -LiteralPath (Join-Path $PSScriptRoot '..')
    try {
        & $pythonExe -m tests.test_tp4 --cuda
        if ($LASTEXITCODE -ne 0) { throw "TP4 smoke test exited with $LASTEXITCODE" }
        & $pythonExe -m tests.test_comfy_integration --cuda
        if ($LASTEXITCODE -ne 0) { throw "TP4 H3 block integration test exited with $LASTEXITCODE" }
    } finally {
        Pop-Location
        $env:PYTHONPATH = $previousPythonPath
    }
    return
}

Push-Location -LiteralPath $ComfyRoot
try {
    $comfyArgs = @('main.py', '--cuda-device', 'all', '--disable-cuda-malloc', '--disable-comfy-compiler',
                   '--listen', $ListenAddress.ToString(), '--port', $Port.ToString())
    if ($TP4Only) {
        $pluginName = [System.IO.DirectoryInfo]::new($PSScriptRoot).Parent.Name
        $comfyArgs += @('--disable-all-custom-nodes', '--whitelist-custom-nodes', $pluginName)
    }
    & $pythonExe @comfyArgs
    if ($LASTEXITCODE -ne 0) { throw "ComfyUI exited with $LASTEXITCODE" }
} finally { Pop-Location }
