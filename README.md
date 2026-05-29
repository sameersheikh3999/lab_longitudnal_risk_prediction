# Reconsidering Explicit Longitudinal Mammography Alignment for Enhanced Breast Cancer Risk Prediction
This is the code for our MICCAI 2025 paper. For more details, please refer to our paper. Preprint available at: https://arxiv.org/abs/2506.19363

## Table of Contents
1. [Introduction](#introduction)
2. [Method](#method)
3. [Datasets](#datasets)
4. [Results / Key findings of the paper](#results--key-findings-of-the-paper)
5. [Reproduction of the results](#reproduction-of-the-results)
6. [Citation](#citation)
## Introduction
Risk prediction estimates the probability of developing breast cancer within a
specified time frame, focusing on a 5-year period following a specific mammogram. However, effective use of longitudinal mammograms requires precise spatial alignment or registration, as misalignment
can obscure abnormalities and distort risk assessments. This is challenging due  to the non-rigid nature of breast tissue and variations in breast compression
during examinations. To address the lack of insights into the choice of alignment, this study aims to
evaluate explicit alignment strategies for longitudinal mammography and their
impact on risk prediction. We examine whether alignment should occur at the
image or feature level. To facilitate efficient image level alignment, we introduce MammoRegNet, the first deep learning-based image registration model for aligning longitudinal mammography images.

## Method
We compare different explicit alignment strategies to assess their impact on risk prediction performance

  **1) NoAlign:** Direct feature extraction without alignment

  **2) FeatAlign:** Feature-level alignment (jointly training of alignment and risk prediction)
  
  **3) FeatAlignReg:** Similar to FeatAlign, we only extend the alignment Loss with a regularization loss

  **4) ImgAlign:** Image-level alignment with MammoRegNet (pretrained MammoRegNet)
  
  **5) ImgFeatAlign:** Applying MammoRegNet’s deformation field in feature space (pretrained MammoRegNet)


<div align="center">
  <table>
    <tr>
      <td align="center">
        <img src="Figures/NoAlign.png" alt="Image 1" width="270"/><br>
        <em>(a) NoAlign</em>
      </td>
      <td align="center">
        <img src="Figures/FeatAlign.png" alt="Image 2" width="400"/><br>
        <em>(b) FeatAlign</em>
      </td>
    </tr>
    <tr>
      <td align="center">
        <img src="Figures/ImgFeatAlign.png" alt="Image 3" width="320"/><br>
        <em>(c) ImgAlign</em>
      </td>
      <td align="center">
        <img src="Figures/ImgAlign.png" alt="Image 4" width="390"/><br>
        <em>(d) ImgFeatAlign</em>
      </td>
    </tr>
  </table>
</div>

## Datasets
We used two large, publicly available mammography datasets :
- **Emory Breast Imaging Dataset (EMBED)**: https://aws.amazon.com/marketplace/pp/prodview-unw4li5rkivs2#overview}
- **Cohort of Screen-Aged Women Case Control (CSAW-CC)**: https://snd.se/en/catalogue/dataset/2021-204-1

## Results / Key findings of the paper
**Effect of Feature- vs. Image-Level Alignment on Risk Prediction**: 
- We assess the impact of feature-level and image-level alignment on risk prediction
performance

  → Image-level alignment is superior to representation-level alignment leading to better risk prediction performance

<p align="center">
  <img src="Figures/Table_new.png" alt="Image 1" width="700"/>
</p>
<p align="center">
  <em>1–5 Year Breast Cancer Risk Prediction of different alignment methods: C-index and AUC with 95% CI in parentheses.</em>
</p>

**In-Depth Analysis of Weighting and Alignment**:
- We further explore how different weightings of the alignment loss in the jointly training of feature alignment and risk prediction (in FeatAling) affect risk prediction performance 

    → Increasing the alignment weight improves deformation field quality by reducing negative Jacobian determinants but decreases risk prediction performance.  This shows that there is a trade-off between alignment quality and predictive performance

- We also evaluate feature-level and image-level alignment across  breast density categories
    
    → Image-level alignment (ImgAlign) performs best across the different density categories especially for dense breast tissue

<p align="center">
  <img src="Figures/Risk_prediction_final_new.png" alt="Image 1" width="700"/>
</p>
<p align="center">
  <em>Analysis of Weighting and Alignment</em>
</p>



## Reproduction of the results
For reproducing the results follow the instructions below:

**Important**: for each script in the `scripts` folder, make sure you update the paths to load the correct datasets and export the results in your favorite directory.

### 1) Requirements
Requirements are in the requirements.txt file

### 2) Pre-processing of the datasets
The preprocessing step ensures that the datasets are properly prepared before training.

The `preprocessing` folder contains  the necessary scripts to preprocess images and split the datasets into training, validation and test.

To preprocess the EMBED dataset, use: `preprocessing/preprocess_img_embed.py`

To preprocess the CSAW-CC dataset, use: `preprocessing/preprocess_img_csaw_cc.py`

To split both datasets into training, validation, and test sets, use: `preprocessing/split_data.py`

For the risk prediction, create a CSV file describing your dataset by running the notebooks in the `notebooks` folder

### 3) Training 
#### 3.1) MammoRegNet
For training MammoRegNet run `scripts/train_MammoRegNet.sh`

#### 3.2) Risk prediction models
For training the risk prediction models run `scripts/train_risk_NoAlign.sh`, `scripts/train_risk_FeatAlign.sh`, `scripts/train_risk_FeatAlignReg.sh`, `scripts/train_risk_ImgAlign.sh`, and `scripts/train_risk_ImgFeatAlign.sh`

### 4) Inference 
#### 4.1) MammoRegNet
Run `scripts/test_MammoRegNet.sh`

#### 4.2) Risk prediction models
Run `scripts/test_risk_NoAlign.sh`, `scripts/test_risk_FeatAlign.sh`, `scripts/test_risk_FeatAlignReg.sh`, `scripts/test_risk_ImgAlign.sh`, and `scripts/test_risk_ImgFeatAlign.sh`


## Recent training improvements (Apr 2026)
The risk prediction pipeline now includes practical updates to improve validation stability and C-index optimization:

### 1) Deterministic validation/test pair selection
- Updated:
  - `src/dataloaders/risk_prediction/dataset_embed.py`
  - `src/dataloaders/risk_prediction/dataset_csaw.py`
- Behavior:
  - `train`: still samples prior/current pairs stochastically for regularization.
  - `val` and `test`: now use deterministic consecutive pairs from the indexed split.
- Why:
  - Validation/test metrics are now comparable across epochs/runs instead of changing due to random pair sampling.

### 2) Weighted fused/cur/prior risk loss
- Updated:
  - `src/train/main_train_risk_prediction.py`
  - `src/train/train_risk_prediction.py`
- Added CLI arguments:
  - `--risk_weight_fused` (default `1.0`)
  - `--risk_weight_cur` (default `0.2`)
  - `--risk_weight_pri` (default `0.2`)
- Why:
  - Gives more optimization focus to fused prediction (main target for model selection/C-index).

### 3) Optional pairwise ranking loss (C-index oriented)
- Updated:
  - `src/train/train_risk_prediction.py`
- Added CLI arguments:
  - `--rank_loss_weight` (default `0.0`, disabled)
  - `--rank_margin` (default `0.0`)
- Behavior:
  - When enabled, a pairwise hinge ranking loss on fused risk score is added to BCE.
  - Comparable pairs are built where one sample has an observed earlier event.
- Why:
  - BCE alone is not directly aligned with ranking metrics; this term can improve C-index.

### 4) Suggested run settings
- Strong baseline:
  - `--risk_weight_fused 1.0 --risk_weight_cur 0.2 --risk_weight_pri 0.2 --rank_loss_weight 0.0`
- Ranking-enabled trial:
  - `--risk_weight_fused 1.0 --risk_weight_cur 0.2 --risk_weight_pri 0.2 --rank_loss_weight 0.05 --rank_margin 0.0`
- If ranking term is unstable, reduce to:
  - `--rank_loss_weight 0.01`

### 5) What to compare after these updates
- Compare old vs new by:
  - best validation C-index
  - gap between train and validation C-index
  - epoch-to-epoch variance in validation metrics
- Expectation:
  - Lower metric noise and more reliable model selection from validation.

### 6) ROI branch (temporal salience) — extended pipeline (Apr 2026)

When `--use_roi_branch True` with `--use_img_alignment True`, the model builds **top-K spatial ROIs** from the longitudinal difference map, encodes aligned patch pairs, pools them, and concatenates the result into the **fused** risk head (alongside global features). The following options add behavior beyond the original mean-abs-diff salience + mean patch fusion:

| CLI | Purpose |
| ----- | ----- |
| `--roi_importance_mode` | **`diff_abs_mean`** (default): channel-mean absolute difference — matches the first ROI implementation. **`diff_sq_mean`**: emphasizes larger discrepancies. **`diff_times_structure`**: salience is proportional to temporal difference times absolute current appearance so ROIs favor regions where both anatomy and change are strong (image or feature map, depending on `--roi_from_feature`). |
| `--roi_pair_encoding` | **`mean`**: average current vs warped patch embeddings (baseline). **`delta_cat`**: concatenate `[e_cur; e_warp − e_cur]` and linearly project to 512-d so the fused representation stresses **local longitudinal change** within each ROI. |
| `--roi_time_conditioning` | **`True`**: apply a light FiLM-style scale/shift to the **pooled ROI vector** from `time_gap` (years between exams), so ROI aggregation can depend on spacing between mammograms. |

**Checkpoint compatibility:** Defaults (`diff_abs_mean`, `mean`, `False`) keep the same trainable layout as before (attention logits over ROIs unchanged). Enabling `delta_cat` or `time_conditioning` introduces **new parameters**; match these flags when loading weights (or use `strict=False` only if you intentionally transfer partial checkpoints).

### 7) Validation metrics: C-index vs yearly AUC (ImgAlign training CSV / W&B)

Image-alignment training logs **Uno IPCW C-index** over the full discrete risk trajectory (same as evaluation code using `concordance_index_ipcw`), plus **landmark / cumulative-incidence style AUC per follow-up year** (years 1–5) via `compute_auc_x_year_auc`.

Additionally, each epoch records **`auc_macro_mean`**: the mean of yearly AUC values that could be computed numerically (ignores years reported as `NA` when the validation fold has too few positives). This gives a single scalar summary complementary to the headline **validation C-index** (CSV column `auc_macro_mean`, W&B metric `Validation macro mean AUC`).


 

## Citation
If you use this code or models in your scientific work, please kindly cite our paper: 
```bibtex
@inproceedings{,
  title={Reconsidering Explicit Longitudinal Mammography Alignment for Enhanced Breast Cancer Risk Prediction},
  author={Thrun, Solveig and Hansen, Stine and Sun, Zijun and Blum, Nele and Salahuddin A., Suaiba  and Wickstrøm, Kristoffer and Wetzer, Elisabeth and Jenssen, Robert and Stille, Maik and Kampffmeyer, Michael},
  booktitle={International Conference on Medical Image Computing and Computer-Assisted Intervention},
  pages={ },
  year={2025},
  organization={Springer}
}
