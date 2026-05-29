"""
Exam-level multi-view longitudinal dataset for EMBED risk prediction.

Each sample groups four standard views (L_CC, L_MLO, R_CC, R_MLO) with current/prior
image pairs aligned by laterality and view, plus per-view availability masks.
"""

import os
import random
import re
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.dataloaders.risk_prediction.dataset_embed import imgunit16, map_density

VIEW_KEYS = ("L_CC", "L_MLO", "R_CC", "R_MLO")

# Regex: patientid_L_CC_YYYY-MM-DD_suffix.png
PNG_PATTERN = re.compile(r"(\d+)_([LR])_([A-Z]+)_(\d{4}-\d{2}-\d{2})_.*\.png", re.IGNORECASE)


def _view_key(laterality: str, view: str) -> str:
    return f"{str(laterality).upper()}_{str(view).upper()}"


def _build_survival_targets(time_to_cancer, years_last_followup):
    """Same 6-step discrete survival targets as BreastCancerRiskDataset."""
    time_to_cancer = int(time_to_cancer)
    years_last_followup = int(years_last_followup)

    if time_to_cancer == 0:
        time_to_cancer = 1
    time_to_cancer = time_to_cancer - 1
    any_cancer = time_to_cancer < 5

    target = np.zeros(6, dtype=np.float32)
    target_prior = np.zeros(6, dtype=np.float32)

    if any_cancer:
        time_at_event = int(time_to_cancer)
        event_observed = 1
        target[time_at_event:] = 1
        target[-1] = 0
    else:
        if years_last_followup == 0:
            years_last_followup = 1
        time_at_event = int(min(years_last_followup, 5)) - 1
        event_observed = 0
        target[-1] = 1

    y_mask = np.array([1] * (time_at_event + 1) + [0] * (6 - (time_at_event + 1)), dtype=np.float32)
    return target, target_prior, y_mask, y_mask.copy(), event_observed, time_at_event


def collate_multiview_exam(batch):
    """Stack exam-level dicts into batched tensors for DataLoader."""
    out = {}
    for vk in VIEW_KEYS:
        out[vk] = {
            "current": torch.stack([sample[vk]["current"] for sample in batch], dim=0),
            "prior": torch.stack([sample[vk]["prior"] for sample in batch], dim=0),
            "mask": torch.stack(
                [sample[vk]["mask"] for sample in batch], dim=0
            ).to(torch.float32),
        }
    out["density"] = [sample["density"] for sample in batch]
    out["density_idx"] = torch.tensor(
        [sample["density_idx"] for sample in batch], dtype=torch.long
    )
    out["target"] = torch.tensor(np.stack([sample["target"] for sample in batch]))
    out["target_prior"] = torch.tensor(
        np.stack([sample["target_prior"] for sample in batch])
    )
    out["y_mask"] = torch.tensor(np.stack([sample["y_mask"] for sample in batch]))
    out["y_mask_prior"] = torch.tensor(
        np.stack([sample["y_mask_prior"] for sample in batch])
    )
    out["event_observed"] = torch.tensor(
        [sample["event_observed"] for sample in batch], dtype=torch.float32
    )
    out["event_times"] = torch.tensor(
        [sample["event_times"] for sample in batch], dtype=torch.float32
    )
    out["time_gap"] = torch.tensor(
        [sample["time_gap"] for sample in batch], dtype=torch.float32
    )
    out["patient_id"] = [sample["patient_id"] for sample in batch]
    out["exam_id"] = [sample["exam_id"] for sample in batch]
    out["study_date_anon"] = [sample["study_date_anon"] for sample in batch]
    return out


class MultiViewLongitudinalDataset(Dataset):
    """
    Exam-level dataset: one sample = one current exam + chronologic prior exam,
    four views with current/prior PNG tensors and availability masks.
    """

    DENSITY_TO_IDX = {"A": 0, "B": 1, "C": 2, "D": 3, "NA": 4}

    def __init__(
        self,
        csv_file,
        image_dir,
        mode,
        transforms=None,
        n_years=5,
        deterministic_pairs=False,
    ):
        self.data = pd.read_csv(csv_file, low_memory=False)
        self.data["study_date_anon"] = pd.to_datetime(
            self.data["study_date_anon"], errors="coerce"
        ).dt.strftime("%Y-%m-%d")
        self.data_dir = image_dir
        self.mode = mode
        self.transform = transforms
        self.n_years = n_years
        self.deterministic_pairs = bool(deterministic_pairs)

        self.png_index = self._index_png_files()
        self._placeholder_shape = self._infer_placeholder_shape()
        self.exam_records = self._build_exam_records()
        self.samples = self._build_exam_samples()

    def _infer_placeholder_shape(self):
        folder = os.path.join(self.data_dir, self.mode).replace("\\", "/")
        if not os.path.isdir(folder):
            return (1, 512, 512)
        for fn in os.listdir(folder):
            if fn.lower().endswith(".png"):
                with Image.open(os.path.join(folder, fn)) as im:
                    w, h = im.size
                return (1, h, w)
        return (1, 512, 512)

    def _index_png_files(self):
        """Map (patient_id, lat, view, study_date) -> filename."""
        folder = os.path.join(self.data_dir, self.mode).replace("\\", "/")
        index = {}
        if not os.path.isdir(folder):
            return index
        for filename in os.listdir(folder):
            match = PNG_PATTERN.match(filename)
            if not match:
                continue
            pid, lat, view, date_token = match.groups()
            key = (str(pid), lat.upper(), view.upper(), date_token)
            if key not in index:
                index[key] = filename
        return index

    def _build_exam_records(self):
        """
        One record per (patient_id, exam_id, study_date_anon) with CSV metadata
        and resolved PNG paths per standard view key.
        """
        group_cols = ["patient_id", "exam_id", "study_date_anon"]
        records = []
        grouped = self.data.groupby(group_cols, dropna=False)

        for (patient_id, exam_id, study_date), grp in grouped:
            if pd.isna(study_date) or str(study_date) == "NaT":
                continue
            row0 = grp.iloc[0]
            view_paths = {}
            for _, row in grp.iterrows():
                lat = str(row["ImageLateralityFinal"]).upper()
                view = str(row["view"]).upper()
                vk = _view_key(lat, view)
                if vk not in VIEW_KEYS:
                    continue
                key = (str(patient_id), lat, view, str(study_date))
                fn = self.png_index.get(key)
                if fn:
                    view_paths[vk] = fn

            if not view_paths:
                continue

            ttc = row0.get("Time_to_Cancer_Years", np.nan)
            if pd.isna(ttc):
                ttc = 6
            else:
                ttc = int(ttc)
            ylf = row0.get("years_last_followup", 0)
            if pd.isna(ylf):
                ylf = 0
            ylf = int(ylf)
            density_raw = row0.get("density", np.nan)
            density = map_density(density_raw) if not pd.isna(density_raw) else "NA"

            records.append(
                {
                    "patient_id": str(patient_id),
                    "exam_id": str(exam_id),
                    "study_date_anon": str(study_date),
                    "study_dt": datetime.strptime(str(study_date), "%Y-%m-%d"),
                    "view_paths": view_paths,
                    "time_to_cancer": ttc,
                    "years_last_followup": ylf,
                    "density": density,
                    "label": row0.get("Label", ""),
                }
            )
        return records

    def _build_exam_samples(self):
        """Chronologic exam chains per patient; each sample = current exam + immediate prior."""
        by_patient = defaultdict(list)
        for rec in self.exam_records:
            by_patient[rec["patient_id"]].append(rec)

        samples = []
        for _pid, exams in by_patient.items():
            exams = sorted(exams, key=lambda r: r["study_dt"])
            for i in range(1, len(exams)):
                samples.append(
                    {
                        "current": exams[i],
                        "prior": exams[i - 1],
                        "patient_id": exams[i]["patient_id"],
                    }
                )
        return samples

    def __len__(self):
        return len(self.samples)

    def _load_tensor(self, filename):
        path = os.path.join(self.data_dir, self.mode, filename)
        pil = Image.open(path)
        arr = np.array(pil)
        arr = imgunit16(arr)
        arr = (arr - 7047.99) / 12005.5
        tensor = torch.from_numpy(arr).unsqueeze(0).to(torch.float16)
        if self.transform is not None:
            tensor = self.transform(tensor.to(torch.float32)).squeeze(0)
        return tensor

    def _blank_tensor(self):
        c, h, w = self._placeholder_shape
        return torch.zeros(c, h, w, dtype=torch.float16)

    def __getitem__(self, idx):
        if self.mode == "train" and not self.deterministic_pairs:
            sample_meta = random.choice(self.samples)
        else:
            sample_meta = self.samples[idx]

        cur_exam = sample_meta["current"]
        pri_exam = sample_meta["prior"]

        time_gap = abs(cur_exam["study_dt"].year - pri_exam["study_dt"].year)
        time_gap = min(max(time_gap, 0), self.n_years)

        ttc = cur_exam["time_to_cancer"]
        if ttc == 0:
            ttc = 1
        if pd.isna(ttc):
            ttc = 6
        target, target_prior, y_mask, y_mask_prior, event_observed, event_times = (
            _build_survival_targets(ttc, cur_exam["years_last_followup"])
        )

        density = cur_exam["density"]
        density_idx = self.DENSITY_TO_IDX.get(density, 4)

        item = {
            "density": density,
            "density_idx": density_idx,
            "label": cur_exam["label"],
            "target": target,
            "target_prior": target_prior,
            "y_mask": y_mask,
            "y_mask_prior": y_mask_prior,
            "event_observed": event_observed,
            "event_times": event_times,
            "time_gap": float(time_gap),
            "patient_id": cur_exam["patient_id"],
            "exam_id": cur_exam["exam_id"],
            "study_date_anon": cur_exam["study_date_anon"],
        }

        folder = os.path.join(self.data_dir, self.mode)
        for vk in VIEW_KEYS:
            cur_fn = cur_exam["view_paths"].get(vk)
            pri_fn = pri_exam["view_paths"].get(vk)
            if cur_fn and pri_fn:
                cur_t = self._load_tensor(cur_fn)
                pri_t = self._load_tensor(pri_fn)
                mask = 1.0
            else:
                cur_t = self._blank_tensor()
                pri_t = self._blank_tensor()
                mask = 0.0
            item[vk] = {
                "current": cur_t,
                "prior": pri_t,
                "mask": torch.tensor(mask, dtype=torch.float32),
            }

        return item
