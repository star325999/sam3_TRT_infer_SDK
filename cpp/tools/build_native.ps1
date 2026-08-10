[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$CppRoot = Split-Path -Parent $PSScriptRoot
$Build = Join-Path $CppRoot ".artifacts\build"
$OpenCV = Join-Path $CppRoot ".artifacts\deps\opencv-install"
$CMake = (Get-Command cmake -ErrorAction Stop).Source

if (-not $env:SAM3_TRT_ROOT) { throw "Set SAM3_TRT_ROOT to TensorRT-10.16.1.11" }
if (-not $env:SAM3_CUDA_ROOT -and -not $env:CUDA_PATH) { throw "Set SAM3_CUDA_ROOT or CUDA_PATH to CUDA 12.8" }

& $CMake -S $CppRoot -B $Build -G "Visual Studio 17 2022" -A x64 `
    "-DSAM3_TRT_ROOT=$env:SAM3_TRT_ROOT" `
    "-DSAM3_CUDA_ROOT=$(if ($env:SAM3_CUDA_ROOT) { $env:SAM3_CUDA_ROOT } else { $env:CUDA_PATH })" `
    "-DSAM3_OPENCV_ROOT=$OpenCV"
if ($LASTEXITCODE -ne 0) { throw "SAM3 native CMake configure failed" }
& $CMake --build $Build --config Release --parallel
if ($LASTEXITCODE -ne 0) { throw "SAM3 native Release build failed" }
Write-Host "C++ Client/Worker/Builder generated: $Build\Release"
