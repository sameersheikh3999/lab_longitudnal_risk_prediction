@echo off
setlocal EnableExtensions
REM Must match run_risk_img_align_embed_roi_fp32.bat (id 403, paths, flags).

pushd "%~dp0.." >nul || exit /b 1
set "REPO=%CD%"
popd >nul

set "PYTHON_EXE=python"
set "TRAINING_ID=403"
set "OUT_DIR=%REPO%\runs\risk_img_align_embed_roi_fp32"
set "DATA_ROOT=%REPO%\data_root"
set "CSV=%REPO%\combined_cases_with_followup.csv"
set "REG_CKPT=%REPO%\runs\mammoreg_embed_align_from_scratch\best_model_registration_id_101.pth"
set "CKPT=%OUT_DIR%\checkpoint_risk_latest_id_%TRAINING_ID%.pth"

set "PYTHONPATH=%REPO%"
set "KMP_DUPLICATE_LIB_OK=TRUE"
cd /d "%REPO%" || exit /b 1

if not exist "%CKPT%" (
  echo [ERROR] No checkpoint: "%CKPT%"
  pause
  exit /b 1
)

"%PYTHON_EXE%" "%REPO%\src\train\main_train_risk_prediction.py" ^
  --csv_file "%CSV%" ^
  --data_root "%DATA_ROOT%" ^
  --path_out_dir "%OUT_DIR%" ^
  --id_training %TRAINING_ID% ^
  --dataset EMBED ^
  --augmentations False ^
  --use_scheduler True ^
  --use_img_alignment True ^
  --use_roi_branch True ^
  --path_registration_ckpt "%REG_CKPT%" ^
  --batch_size 10 ^
  --num_workers 8 ^
  --prefetch_factor 4 ^
  --no_wandb ^
  --seed 2023 ^
  --no_amp ^
  --resume_latest

set "EC=%ERRORLEVEL%"
echo [INFO] Exit %EC%
pause
exit /b %EC%
