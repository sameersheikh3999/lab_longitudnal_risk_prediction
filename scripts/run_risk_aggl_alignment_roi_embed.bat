@echo off
setlocal EnableExtensions
REM =============================================================================
REM Thesis AGGL: alignment_roi — hybrid temporal diff map + top-K ROI local encoder.
REM Pipeline per pair: MammoRegNet(current,prior)->aligned prior;
REM                    risk net uses current + aligned prior + diff + ROI crops.
REM MammoRegNet frozen; optimizer trains risk weights only (verified at startup).
REM RTX 4080 16GB: batch 8 (raise to 10 if VRAM headroom; lower to 6 if OOM).
REM FP32 default for AGGL (--no_amp unless you pass --risk_use_amp explicitly).
REM Registration checkpoint: mammoreg_embed_align_from_scratch id 101.
REM =============================================================================

pushd "%~dp0.." >nul || exit /b 1
set "REPO=%CD%"
popd >nul

set "PYTHON_EXE=python"
set "TRAINING_ID=500"
set "OUT_DIR=%REPO%\runs\risk_aggl_alignment_roi_embed"
set "DATA_ROOT=%REPO%\data_root"
set "CSV=%REPO%\combined_cases_with_followup.csv"
set "REG_CKPT=%REPO%\runs\mammoreg_embed_align_from_scratch\best_model_registration_id_101.pth"

set "PYTHONPATH=%REPO%"
set "KMP_DUPLICATE_LIB_OK=TRUE"
cd /d "%REPO%" || exit /b 1

if not exist "%CSV%" ( echo [ERROR] Missing CSV: "%CSV%" & pause & exit /b 1 )
if not exist "%DATA_ROOT%\train\" ( echo [ERROR] Missing train & pause & exit /b 1 )
if not exist "%DATA_ROOT%\val\" ( echo [ERROR] Missing val & pause & exit /b 1 )
if not exist "%REG_CKPT%" ( echo [ERROR] Missing reg ckpt & pause & exit /b 1 )

echo [INFO] AGGL alignment_roi ^| out=%OUT_DIR% ^| id=%TRAINING_ID% ^| batch=8 FP32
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
  --use_img_feat_alignment False ^
  --path_registration_ckpt "%REG_CKPT%" ^
  --risk_model_type alignment_roi ^
  --aggl_roi_top_k 4 ^
  --aggl_roi_size 224 ^
  --aggl_lambda_pixel 1.0 ^
  --aggl_lambda_feature 0.0 ^
  --aggl_roi_pooling attention ^
  --batch_size 8 ^
  --num_workers 8 ^
  --prefetch_factor 4 ^
  --no_wandb ^
  --seed 2023 ^
  --no_amp

set "EC=%ERRORLEVEL%"
echo [INFO] Exit %EC%
pause
exit /b %EC%
