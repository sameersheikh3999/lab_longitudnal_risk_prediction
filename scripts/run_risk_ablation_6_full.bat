@echo off
setlocal EnableExtensions
REM Ablation 6 from scratch: ImgAlign + ROI + multi-view + bilateral (id 606).

pushd "%~dp0.." >nul || exit /b 1
set "REPO=%CD%"
popd >nul

set "PYTHON_EXE=python"
set "TRAINING_ID=606"
set "OUT_DIR=%REPO%\runs\risk_ablation_6_full"
set "DATA_ROOT=%REPO%\data_root"
set "CSV=%REPO%\combined_cases_with_followup.csv"
set "REG_CKPT=%REPO%\runs\mammoreg_embed_align_from_scratch\best_model_registration_id_101.pth"

set "PYTHONPATH=%REPO%"
set "KMP_DUPLICATE_LIB_OK=TRUE"
cd /d "%REPO%" || exit /b 1

"%PYTHON_EXE%" -m src.train.main_train_risk_prediction ^
  --csv_file "%CSV%" ^
  --data_root "%DATA_ROOT%" ^
  --path_out_dir "%OUT_DIR%" ^
  --id_training %TRAINING_ID% ^
  --dataset EMBED ^
  --augmentations False ^
  --use_scheduler True ^
  --use_img_alignment True ^
  --path_registration_ckpt "%REG_CKPT%" ^
  --use_roi_branch True ^
  --use_multiview ^
  --use_bilateral_asymmetry ^
  --num_epochs 20 ^
  --batch_size 2 ^
  --num_workers 4 ^
  --prefetch_factor 4 ^
  --pin_memory True ^
  --no_amp ^
  --no_wandb ^
  --seed 2023

set "EC=%ERRORLEVEL%"
echo [INFO] Exit code: %EC%
pause
exit /b %EC%
