@echo off
setlocal
pushd "%~dp0standalone_cpp_v12" || exit /b 1
for %%F in (..\unet\model.safetensors ..\textencoder\model.safetensors ..\tokenizer\vocab.json ..\tokenizer\merges.txt ..\DWDhead\sd15_dwd_l4_ema.safetensors) do if not exist "%%F" (
 echo Missing %%F - see START_HERE.txt
 goto fail
)
where cublasLt64_13.dll >nul 2>&1 || (
 echo Install CUDA Toolkit 13.x including cuBLAS and add its DLL directory to PATH.
 goto fail
)
set "HYPER_DWD_FP8=1"
set "HYPER_SPARGE_S1=1"
set "HYPER_SPARGE_TAU=6"
set "HYPER_SPARGE_SIM=0.55"
set "HYPER_CFG_CACHE=1"
set "HYPER_CFG_STEPS=2"
set "HYPER_TOME=0"
set "HYPER_TOME_LATE=0"
set "HYPER_TOME_LATE_STEPS=0"
set "HYPER_SHARE_PREFIX=1"
set "HYPER_PACK_PLAN=0"
set "HYPER_IMPLICIT=0"
if not exist output mkdir output
hyper_sm120.exe --root .. --mode exact --width 512 --height 512 --steps 8 --guidance 2.0 --seed 42 --warmup 2 --repeat 9 --prompt "A red vintage car parked in the desert at sunset" --output output\car.png
if errorlevel 1 goto fail
popd
pause
exit /b 0
:fail
popd
pause
exit /b 1
