param(
    [switch]$Rebuild
)

$ErrorActionPreference = 'Stop'

$V12Dir      = $PSScriptRoot
$RootDir    = Split-Path -Parent $V12Dir
$IncDir     = Join-Path $V12Dir "include"
$SrcDir     = Join-Path $V12Dir "src"
$BuildDir   = Join-Path $V12Dir "build"
$CutlassInc = Join-Path $RootDir "runtime\sm120\third_party\cutlass\include"
$OutExe     = Join-Path $V12Dir "hyper_sm120.exe"

if (-not (Test-Path $BuildDir)) { New-Item -ItemType Directory -Path $BuildDir | Out-Null }

# Import MSVC x64 environment if cl.exe is not already on PATH
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        $vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
        if (Test-Path $vcvars) {
            cmd /c "`"$vcvars`" && set" | ForEach-Object {
                if ($_ -match '^([^=]+)=(.*)$') {
                    [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process')
                }
            }
        }
    }
}

$nvccFlags = @(
    "-arch=sm_120a",
    "-std=c++20",
    "-O3",
    "--use_fast_math",
    "--expt-relaxed-constexpr",
    "-allow-unsupported-compiler",
    "-diag-suppress", "2908,20011",
    "-I$IncDir",
    "-I$CutlassInc",
    "-I$RootDir\runtime\sm120\third_party\cutlass\tools\util\include",
    "-Xcompiler", "/O2 /EHsc /bigobj /Zc:preprocessor /Zc:__cplusplus /wd5105 /wd5285"
)

$sources = @(
    "hyper_nvfp4_attn.cu",
    "hyper_gemm_evt.cu",
    "hyper_pack.cu",
    "hyper_implicit.cu",
    "hyper_unet_graph.cu",
    "hyper_main.cpp"
)

$coreHdr = Join-Path $IncDir "hyper_sm120_core.h"
$hdrTime = if (Test-Path $coreHdr) { (Get-Item $coreHdr).LastWriteTime } else { [datetime]::MinValue }

$implicitTime = (Get-Item (Join-Path $IncDir "hyper_implicit.h")).LastWriteTime
$implicitTime = (Get-Item (Join-Path $IncDir "test7_layout.h")).LastWriteTime, $implicitTime | Sort-Object -Descending | Select-Object -First 1
& cl.exe /nologo /std:c++20 /O2 /EHsc "/I$IncDir" "/Fo$BuildDir\pack_test7.obj" "/Fe$BuildDir\pack_test7.exe" "$SrcDir\pack_test7.cpp"
if ($LASTEXITCODE -ne 0) { throw "Failed compiling offline Test 7 packer" }
$objs = @()


foreach ($file in $sources) {
    $srcPath = Join-Path $SrcDir $file
    $objPath = Join-Path $BuildDir ([System.IO.Path]::ChangeExtension($file, ".obj"))
    $objs += $objPath

    $needBuild = $Rebuild -or (-not (Test-Path $objPath)) -or
                 ((Get-Item $srcPath).LastWriteTime -gt (Get-Item $objPath).LastWriteTime) -or
                 ($hdrTime -gt (Get-Item $objPath).LastWriteTime) -or (($file -in "hyper_implicit.cu","hyper_unet_graph.cu") -and ($implicitTime -gt (Get-Item $objPath).LastWriteTime))
    if ($needBuild) {
        Write-Host "[nvcc] $file"
        & nvcc @nvccFlags -c $srcPath -o $objPath
        if ($LASTEXITCODE -ne 0) { throw "Failed compiling $file" }
    }
}
Write-Host "[link] $OutExe"
$oldTemp, $oldTmp = $env:TEMP, $env:TMP
try {
    $env:TEMP = $env:TMP = $BuildDir
    & nvcc -arch=sm_120a -allow-unsupported-compiler @objs -lcublasLt -o $OutExe
} finally { $env:TEMP, $env:TMP = $oldTemp, $oldTmp }
if ($LASTEXITCODE -ne 0) { throw "Failed linking $OutExe" }

Write-Host "[DONE] Built HyperSM120 runtime: $OutExe"
