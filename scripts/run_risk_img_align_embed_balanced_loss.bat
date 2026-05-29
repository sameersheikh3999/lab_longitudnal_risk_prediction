@echo off
setlocal EnableExtensions
REM =============================================================================
REM EMBED ImgAlign risk — FP32, fused/cur/pri BCE weights 1:1:1, no ROI, no rank loss.
REM RTX 4080 16GB: batch 12, workers 4 (adjust prefetch in CLI if needed).
REM Match resume script exactly on ids/paths/flags.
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

set "PYTHONPATH=%REPO%"
set "KMP_DUPLICATE_LIB_OK=TRUE"
cd /d "%REPO%" || exit /b 1

if not exist "%CSV%" ( echo [ERROR] Missing CSV: "%CSV%" & pause & exit /b 1 )
if not exist "%DATA_ROOT%\train\" ( echo [ERROR] Missing train: "%DATA_ROOT%\train" & pause & exit /b 1 )
if not exist "%DATA_ROOT%\val\" ( echo [ERROR] Missing val: "%DATA_ROOT%\val" & pause & exit /b 1 )
if not exist "%REG_CKPT%" ( echo [ERROR] Missing reg ckpt: "%REG_CKPT%" & pause & exit /b 1 )

echo [INFO] Out: %OUT_DIR% ^| id=%TRAINING_ID%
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
  --seed 2023

set "EC=%ERRORLEVEL%"
echo [INFO] Exit code %EC%
pause
exit /b %EC%
