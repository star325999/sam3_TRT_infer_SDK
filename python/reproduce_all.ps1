param([string]$PythonExe='python')
$ErrorActionPreference='Stop'
$PythonRoot=Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot=Split-Path -Parent $PythonRoot
if (-not $env:SAM3_TRT_ROOT) { throw 'Set SAM3_TRT_ROOT to the TensorRT directory containing bin/trtexec.exe' }
$env:PYTHONPATH=Join-Path $PythonRoot 'src'
$env:PATH=(Join-Path $env:SAM3_TRT_ROOT 'bin')+';'+$env:PATH
& $PythonExe (Join-Path $RepoRoot 'common/conversion/extract_model_weights.py')
& $PythonExe (Join-Path $RepoRoot 'common/conversion/run_pytorch_baseline.py')
& $PythonExe (Join-Path $RepoRoot 'common/conversion/export_onnx.py')
& $PythonExe (Join-Path $RepoRoot 'common/conversion/validate_onnx.py')
& $PythonExe (Join-Path $PythonRoot 'tools/build_engines.py')
& $PythonExe (Join-Path $PythonRoot 'tools/run_trt_inference.py')
& $PythonExe -m pytest (Join-Path $PythonRoot 'tests') -q
& $PythonExe (Join-Path $PythonRoot 'tools/benchmark_stability.py')
& $PythonExe (Join-Path $PythonRoot 'tools/package_sdk.py')
Write-Host 'Python reproduction, tests, and Wheel build completed.'
