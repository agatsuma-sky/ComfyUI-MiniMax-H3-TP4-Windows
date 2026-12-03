[CmdletBinding()]
param(
    [string]$ComfyRoot = 'D:\MiniMax-H3\ComfyUI',
    [string]$Repository = 'https://github.com/agatsuma-sky/ComfyUI-MiniMax-H3-TP4-Windows.git',
    [string]$RollbackCommit
)

$ErrorActionPreference = 'Stop'
$branch = 'develop/tp4-windows'
$root = (Resolve-Path -LiteralPath $ComfyRoot).Path
$nodes = Join-Path $root 'custom_nodes'
if (!(Test-Path -LiteralPath (Join-Path $root 'main.py') -PathType Leaf) -or !(Test-Path -LiteralPath $nodes -PathType Container)) {
    throw "Expected a ComfyUI installation at $root"
}
$plugin = Join-Path $nodes 'ComfyUI-MiniMax-H3-TP4-Windows'

function Invoke-Git {
    & git @args
    if ($LASTEXITCODE -ne 0) { throw "git command failed with exit code $LASTEXITCODE" }
}

if (!(Test-Path -LiteralPath $plugin)) {
    if ($RollbackCommit) { throw 'There is no installed TP4 checkout to roll back.' }
    Invoke-Git clone --branch $branch --single-branch -- $Repository $plugin
    Write-Host "Installed $plugin at $(Invoke-Git -C $plugin rev-parse HEAD)"
    return
}

if (!(Test-Path -LiteralPath (Join-Path $plugin '.git') -PathType Container)) {
    throw "Expected a standalone Git checkout at $plugin"
}
$remote = Invoke-Git -C $plugin remote get-url origin
if ($remote -cne $Repository) { throw "The installed checkout uses another origin." }
if (Invoke-Git -C $plugin status --porcelain) { throw 'The installed checkout has uncommitted changes.' }
$previous = Invoke-Git -C $plugin rev-parse HEAD
if ($RollbackCommit) {
    if ($RollbackCommit -notmatch '^[0-9a-fA-F]{7,40}$') { throw 'Pass the previous commit hash to -RollbackCommit.' }
    $revision = Invoke-Git -C $plugin rev-parse --verify "$RollbackCommit^{commit}"
} else {
    Invoke-Git -C $plugin fetch origin $branch
    $revision = Invoke-Git -C $plugin rev-parse FETCH_HEAD
}
Invoke-Git -C $plugin checkout --detach $revision
Write-Host "Active commit $revision. Previous commit $previous."
