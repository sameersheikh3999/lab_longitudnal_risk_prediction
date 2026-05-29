@echo off
setlocal EnableExtensions
REM =============================================================================
REM EMBED ImgAlign risk prediction — FP32 only (NO AMP). Registration frozen from ckpt.
REM Tuned for RTX 4080 16GB: batch 12 FP32 (lower to 10 if OOM), workers 8, prefetch 4.
REM Must match: scripts\resume_risk_img_align_embed_fp32.bat
REM =============================================================================

pushd "%~dp0.." >nul || exit /b 1
set "REPO=%CD%"
popd >nul

set "PYTHON_EXE=python"
set "TRAINING_ID=401"
set "OUT_DIR=%REPO%\runs\risk_img_align_embed_fp32"
set "DATA_ROOT=%REPO%\data_root"
set "CSV=%REPO%\combined_cases_with_followup.csv"
set "REG_CKPT=%REPO%\runs\mammoreg_embed_align_from_scratch\best_model_registration_id_101.pth"

set "PYTHONPATH=%REPO%"
set "KMP_DUPLICATE_LIB_OK=TRUE"
cd /d "%REPO%" || exit /b 1

if not exist "%CSV%" (
  echo [ERROR] Missing CSV: "%CSV%"
  pause
  exit /b 1
)
if not exist "%DATA_ROOT%\train\" (
  echo [ERROR] Missing train folder: "%DATA_ROOT%\train"
  pause
  exit /b 1
)
if not exist "%DATA_ROOT%\val\" (
  echo [ERROR] Missing val folder: "%DATA_ROOT%\val"
  pause
  exit /b 1
)
if not exist "%REG_CKPT%" (
  echo [ERROR] Missing registration checkpoint: "%REG_CKPT%"
  pause
  exit /b 1
)

echo [INFO] Repo:     %REPO%
echo [INFO] Out:      %OUT_DIR%
echo [INFO] Train ID: %TRAINING_ID%
echo [INFO] Reg ckpt: %REG_CKPT%
echo [INFO] FP32 only ^(NO AMP^)
echo.

"%PYTHON_EXE%" "%REPO%\src\train\main_train_risk_prediction.py" ^
  --csv_file "%CSV%" ^
  --data_root "%DATA_ROOT%" ^
  --path_out_dir "%OUT_DIR%" ^
  --id_training %TRAINING_ID% ^
  --dataset EMBED ^
  --augmentations False ^
  --use_scheduler True ^
  --use_img_alignment True ^
  --path_registration_ckpt "%REG_CKPT%" ^
  --batch_size 12 ^
  --num_workers 8 ^
  --prefetch_factor 4 ^
  --no_wandb ^
  --seed 2023 ^
  --no_amp

set "EC=%ERRORLEVEL%"
echo.
echo [INFO] Training exited with code %EC%
pause
exit /b %EC%
