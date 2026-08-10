param([string]$PythonExe='python')
$ErrorActionPreference='Stop'
$CppRoot=Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot=Split-Path -Parent $CppRoot
if (-not $env:SAM3_TRT_ROOT) { throw 'Set SAM3_TRT_ROOT to the TensorRT 10.16.1.11 Full SDK' }
& $PythonExe (Join-Path $RepoRoot 'common/conversion/extract_model_weights.py')
if (-not (Test-Path (Join-Path $RepoRoot 'common/.artifacts/onnx/decoder.onnx'))) {
  & $PythonExe (Join-Path $RepoRoot 'common/conversion/export_onnx.py')
  & $PythonExe (Join-Path $RepoRoot 'common/conversion/validate_onnx.py')
}
& (Join-Path $CppRoot 'tools/build_dependencies.ps1')
& (Join-Path $CppRoot 'tools/build_native.ps1')
& (Join-Path $CppRoot '.artifacts/build/Release/sam3_tiled_inference_test.exe')
& $PythonExe -m pytest (Join-Path $CppRoot 'tests/test_python_validation.py') (Join-Path $CppRoot 'tests/test_cpp_equivalence.py') -q
& $PythonExe (Join-Path $CppRoot 'tools/package_sdk.py') --zip
$Package=Join-Path $CppRoot '.artifacts/package/SAM3_FP32_TRT_CPP_SDK'
& (Join-Path $Package 'sam3_engine_builder.exe') --package-root $Package
& $PythonExe (Join-Path $Package 'tests/target_acceptance.py')
& $PythonExe (Join-Path $Package 'tests/run_tiled_acceptance.py') $Package
Write-Host 'C++ reproduction, tests, and offline ZIP build completed.'
