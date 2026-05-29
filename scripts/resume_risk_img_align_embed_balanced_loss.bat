@echo off
setlocal EnableExtensions
REM =============================================================================
REM Resume -> checkpoint_risk_latest_id_402.pth under balanced-loss run dir.
REM =============================================================================

pushd "%~dp0.." >nul || exit /b 1
set "REPO=%CD%"
popd >nul

set "PYTHON_EXE=python"
set "TRAINING_ID=402"
set "OUT_DIR=%REPO%\runs\risk_img_align_embed_balanced_loss"
set "DATA_ROOT=%REPO%\data_root"
set "CSV=%REPO%\combined_cases_with_followup.csv"
set "REG_CKPT=%REPO%\runs\mammoreg_embed_align_from_scratch\best_model_registration_id_101.pth"
set "CKPT=%OUT_DIR%\checkpoint_risk_latest_id_%TRAINING_ID%.pth"

set "PYTHONPATH=%REPO%"
set "KMP_DUPLICATE_LIB_OK=TRUE"
cd /d "%REPO%" || exit /b 1

if not exist "%CKPT%" (
  echo [ERROR] No checkpoint: "%CKPT%"
  echo Run scripts\run_risk_img_align_embed_balanced_loss.bat first.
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
  --use_roi_branch False ^
  --path_registration_ckpt "%REG_CKPT%" ^
  --risk_weight_fused 1.0 ^
  --risk_weight_cur 1.0 ^
  --risk_weight_pri 1.0 ^
  --rank_loss_weight 0 ^
  --no_amp ^
  --batch_size 12 ^
  --num_workers 4 ^
  --prefetch_factor 4 ^
  --no_wandb ^
  --seed 2023 ^
  --resume_latest

set "EC=%ERRORLEVEL%"
echo [INFO] Exit code %EC%
pause
exit /b %EC%
