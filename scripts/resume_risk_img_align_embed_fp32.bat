@echo off
setlocal EnableExtensions
REM =============================================================================
REM Resume EMBED ImgAlign FP32 risk training from checkpoint_risk_latest_id_<id>.pth
REM Must match: scripts\run_risk_img_align_embed_fp32.bat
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
set "CKPT=%OUT_DIR%\checkpoint_risk_latest_id_%TRAINING_ID%.pth"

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
if not exist "%CKPT%" (
  echo [ERROR] No checkpoint found:
  echo        "%CKPT%"
  echo Run scripts\run_risk_img_align_embed_fp32.bat first.
  pause
  exit /b 1
)

echo [INFO] Resuming: %CKPT%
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
  --no_amp ^
  --resume_latest

set "EC=%ERRORLEVEL%"
echo.
echo [INFO] Training exited with code %EC%
pause
exit /b %EC%
