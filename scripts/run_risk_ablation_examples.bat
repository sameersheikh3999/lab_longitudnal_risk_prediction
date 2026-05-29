@echo off
REM Example ablation commands (ImgAlign + frozen MammoRegNet ckpt 101).
REM Edit TRAINING_ID / OUT_DIR per experiment.

setlocal EnableExtensions
pushd "%~dp0.." >nul || exit /b 1
set "REPO=%CD%"
popd >nul

set "PYTHONPATH=%REPO%"
set "KMP_DUPLICATE_LIB_OK=TRUE"
set "REG=%REPO%\runs\mammoreg_embed_align_from_scratch\best_model_registration_id_101.pth"
set "CSV=%REPO%\combined_cases_with_followup.csv"
set "DATA=%REPO%\data_root"
cd /d "%REPO%"

REM 1. Baseline ImgAlign
REM python -m src.train.main_train_risk_prediction --csv_file "%CSV%" --data_root "%DATA%" --path_out_dir runs\abl_1_baseline --id_training 701 --dataset EMBED --augmentations False --use_scheduler True --use_img_alignment True --path_registration_ckpt "%REG%" --use_roi_branch False --batch_size 12 --num_epochs 20 --no_wandb

REM 2. ImgAlign + ROI
REM python -m src.train.main_train_risk_prediction ... --use_roi_branch True

REM 3. ImgAlign + Multi-view only
REM python -m src.train.main_train_risk_prediction ... --use_multiview --no_bilateral_asymmetry

REM 4. ImgAlign + Multi-view + Bilateral
REM python -m src.train.main_train_risk_prediction ... --use_multiview --use_bilateral_asymmetry

REM 5. ImgAlign + ROI + Multi-view
REM python -m src.train.main_train_risk_prediction ... --use_roi_branch True --use_multiview --no_bilateral_asymmetry

REM 6. Full model
REM python -m src.train.main_train_risk_prediction ... --use_roi_branch True --use_multiview --use_bilateral_asymmetry

echo See comments in scripts\run_risk_ablation_examples.bat for all six experiment templates.
pause
