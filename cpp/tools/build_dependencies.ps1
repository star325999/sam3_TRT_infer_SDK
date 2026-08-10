[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$CppRoot = Split-Path -Parent $PSScriptRoot
$Artifacts = Join-Path $CppRoot ".artifacts"
$Build = Join-Path $Artifacts "deps\opencv-build"
$Install = Join-Path $Artifacts "deps\opencv-install"
$Source = Join-Path $CppRoot "third_party\opencv-src"
$CMake = (Get-Command cmake -ErrorAction Stop).Source
$Library = Join-Path $Install "x64\vc17\staticlib\opencv_core4110.lib"
$Cache = Join-Path $Build "CMakeCache.txt"

if ((Test-Path -LiteralPath $Library) -and (Test-Path -LiteralPath $Cache) -and
    (Select-String -LiteralPath $Cache -SimpleMatch "WITH_ITT:BOOL=OFF" -Quiet)) {
    Write-Host "OpenCV 4.11 static dependency already exists: $Install"
    exit 0
}
if (Test-Path -LiteralPath $Build) { Remove-Item -LiteralPath $Build -Recurse -Force }
if (Test-Path -LiteralPath $Install) { Remove-Item -LiteralPath $Install -Recurse -Force }

& $CMake -S $Source -B $Build -G "Visual Studio 17 2022" -A x64 `
    "-DBUILD_LIST=core,imgproc" `
    "-DBUILD_SHARED_LIBS=OFF" `
    "-DBUILD_TESTS=OFF" `
    "-DBUILD_PERF_TESTS=OFF" `
    "-DBUILD_EXAMPLES=OFF" `
    "-DBUILD_opencv_apps=OFF" `
    "-DBUILD_JAVA=OFF" `
    "-DBUILD_opencv_python3=OFF" `
    "-DWITH_IPP=OFF" `
    "-DWITH_OPENCL=OFF" `
    "-DWITH_ITT=OFF" `
    "-DWITH_FFMPEG=OFF" `
    "-DBUILD_opencv_gapi=OFF" `
    "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded" `
    "-DCMAKE_INSTALL_PREFIX=$Install"
if ($LASTEXITCODE -ne 0) { throw "OpenCV CMake configure failed" }
& $CMake --build $Build --config Release --target INSTALL --parallel
if ($LASTEXITCODE -ne 0) { throw "OpenCV static build failed" }
if (-not (Test-Path -LiteralPath $Library)) { throw "OpenCV library was not installed: $Library" }
Write-Host "OpenCV 4.11 static dependency generated: $Install"
