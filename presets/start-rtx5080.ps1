# Basalt launcher tuned for RTX 5080 (16 GB PCIe 5.0 x16) + Ryzen 7 9800X3D (8C/16T, 128 GB RAM)
$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot
.\bin\basalt.exe serve --config (Join-Path $PSScriptRoot "basalt_config.rtx5080-9800x3d.json") --api-key local @args
