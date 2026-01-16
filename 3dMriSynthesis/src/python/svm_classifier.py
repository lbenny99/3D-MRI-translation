#!/usr/bin/env python3
"""
SVM MRI classifier (Parkinson's vs Healthy) using ROI-restricted voxels.

Directory layout (example):
data_root/
  patient/
    sub-001/
      error_map.nii.gz
      mask.nii.gz        # optional
    sub-002/
      error_map.nii.gz
  control/
    sub-101/
      error_map.nii.gz
      mask.nii.gz        # optional
    ...

Usage:
python svm_roi_classifier.py \
  --data-root /path/to/data_root \
  --atlas /path/to/roi_atlas.nii.gz \
  --rois 5,7,12                     # or --rois-file rois.txt (one ID per line)

Optional:
  --pca 100                         # PCA components (skip to use raw voxels)
  --kernel rbf                      # or linear
  --outdir ./svm_out                # where to save model + plots + csv
  --n-jobs 4
  --cv 5
  --seed 42

Notes:
- The atlas must be in the same voxel grid as the subject error_map volumes.
- If a subject has mask.nii.gz, it is intersected with the ROI mask.
- Features are z-scored (StandardScaler) after train/val split inside CV folds.
"""

import argparse
import os
import sys
import json
import warnings
from pathlib import Path

import numpy as np
import nibabel as nib
from sklearn.model_selection import StratifiedKFold, GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.svm import SVC, LinearSVC
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    RocCurveDisplay, ConfusionMatrixDisplay
)
from sklearn.utils.class_weight import compute_class_weight
from joblib import dump
import matplotlib.pyplot as plt


def parse_args():
    ap = argparse.ArgumentParser(description="ROI-restricted SVM classifier for 3D MRI error maps.")
    ap.add_argument("--data-root", required=True, type=Path, help="Root folder containing patient/ and control/")
    ap.add_argument("--patient-dir", default="patient", help="Name of case class directory (default: patient)")
    ap.add_argument("--control-dir", default="control", help="Name of control class directory (default: control)")
    ap.add_argument("--feature-fname", default="error_map.nii.gz", help="Feature NIfTI filename in each subject folder")
    ap.add_argument("--mask-fname", default="mask.nii.gz", help="Optional subject mask filename")
    ap.add_argument("--atlas", required=True, type=Path, help="ROI atlas NIfTI path (int labels)")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--rois", type=str, help="Comma-separated ROI IDs to include, e.g. 5,7,12")
    group.add_argument("--rois-file", type=Path, help="Text file with one ROI ID per line")
    ap.add_argument("--kernel", choices=["rbf", "linear"], default="rbf", help="SVM kernel")
    ap.add_argument("--pca", type=int, default=None, help="PCA components to apply (omit for none)")
    ap.add_argument("--cv", type=int, default=5, help="Stratified K-folds for GridSearchCV")
    ap.add_argument("--n-jobs", type=int, default=1, help="Parallel jobs for GridSearchCV")
    ap.add_argument("--outdir", type=Path, default=Path("./svm_out"), help="Output directory")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    return ap.parse_args()


def load_nifti(path: Path):
    img = nib.load(str(path))
    data = img.get_fdata(dtype=np.float32)
    return img, data


def list_subjects(class_dir: Path, feature_fname: str):
    subs = []
    if not class_dir.exists():
        return subs
    for sub in sorted(class_dir.iterdir()):
        if not sub.is_dir():
            continue
        feat = sub / feature_fname
        if feat.exists():
            subs.append(sub)
    return subs


def read_roi_list(args):
    if args.rois:
        return sorted({int(x.strip()) for x in args.rois.split(",") if x.strip()})
    ids = []
    with open(args.rois_file, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ids.append(int(line))
    return sorted(set(ids))


def build_roi_mask(atlas_data, roi_ids):
    # atlas assumed integer labels; include voxels where atlas in roi_ids
    atlas_int = np.rint(atlas_data).astype(np.int32)
    roi_mask = np.isin(atlas_int, roi_ids)
    return roi_mask


def load_subject_feature(subject_dir: Path, feat_name: str):
    _, data = load_nifti(subject_dir / feat_name)
    return data


def maybe_load_mask(subject_dir: Path, mask_name: str, expected_shape):
    path = subject_dir / mask_name
    if not path.exists():
        return None
    _, m = load_nifti(path)
    if m.shape != expected_shape:
        warnings.warn(f"Mask shape {m.shape} != expected {expected_shape} for {subject_dir.name}. Ignoring mask.")
        return None
    return m > 0


def extract_features_for_subject(sub_dir: Path, feat_name: str, base_mask: np.ndarray, mask_name: str):
    feat = load_subject_feature(sub_dir, feat_name)
    if feat.shape != base_mask.shape:
        raise ValueError(f"Subject {sub_dir.name} feature shape {feat.shape} differs from atlas shape {base_mask.shape}.")
    m = base_mask.copy()
    subj_mask = maybe_load_mask(sub_dir, mask_name, feat.shape)
    if subj_mask is not None:
        m &= subj_mask
    # Get voxel vector in ROI(s)
    vec = feat[m]
    return vec


def pad_or_fail(vectors):
    """
    If vectors lengths vary, we *fail* by default (likely atlas mismatch or ROI outside mask).
    Alternatively, you could pad with NaNs and impute — but better to be strict here.
    """
    lengths = {len(v) for v in vectors}
    if len(lengths) != 1:
        raise ValueError(f"Inconsistent feature vector lengths across subjects: {sorted(lengths)}")
    return np.vstack([v for v in vectors])


def main():
    args = parse_args()
    np.random.seed(args.seed)
    args.outdir.mkdir(parents=True, exist_ok=True)

    # Discover subjects
    patient_root = args.data_root / args.patient_dir
    control_root = args.data_root / args.control_dir
    patient_subs = list_subjects(patient_root, args.feature_fname)
    control_subs = list_subjects(control_root, args.feature_fname)

    if not patient_subs and not control_subs:
        print("No subjects found. Check --data-root and directory names.", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(patient_subs)} patient subjects, {len(control_subs)} control subjects.")

    # Load atlas and build ROI mask
    atlas_img, atlas_data = load_nifti(args.atlas)
    roi_ids = read_roi_list(args)
    print(f"Using ROI IDs: {roi_ids}")
    roi_mask = build_roi_mask(atlas_data, roi_ids)

    # Extract features
    X_list, y_list, sid_list, grp_list = [], [], [], []
    problems = []

    def handle_class(sub_dirs, label, group_name):
        for sd in sub_dirs:
            try:
                vec = extract_features_for_subject(sd, args.feature_fname, roi_mask, args.mask_fname)
                X_list.append(vec)
                y_list.append(label)
                sid_list.append(sd.name)
                grp_list.append(group_name)
            except Exception as e:
                problems.append((sd, str(e)))

    handle_class(patient_subs, 1, "patient")
    handle_class(control_subs, 0, "control")

    if problems:
        print(f"Skipped {len(problems)} subject(s) due to errors (see log).")
        with open(args.outdir / "skipped_subjects.json", "w") as f:
            json.dump(
                [{"subject": p[0].name, "error": p[1]} for p in problems],
                f, indent=2
            )

    if not X_list:
        print("No usable subjects after extraction.", file=sys.stderr)
        sys.exit(1)

    X = pad_or_fail(X_list)  # shape: (N, V)
    y = np.array(y_list, dtype=int)
    subject_ids = np.array(sid_list)
    groups = np.array(grp_list)

    print(f"Feature matrix shape (subjects × voxels): {X.shape}")

    # Compute class weights (balanced) — for SVC we can pass 'balanced'
    class_weights = "balanced"

    # Build pipeline
    steps = [("scaler", StandardScaler(with_mean=True, with_std=True))]
    if args.pca:
        steps.append(("pca", PCA(n_components=args.pca, random_state=args.seed, svd_solver="auto")))
        print(f"Applying PCA to {args.pca} components.")
    if args.kernel == "rbf":
        clf = SVC(kernel="rbf", class_weight=class_weights, probability=True, random_state=args.seed)
        # Reasonable search grid; tweak as needed
        param_grid = {
            "svc__C": [0.1, 1, 10, 100],
            "svc__gamma": ["scale", "auto", 1e-3, 1e-2, 1e-1],
        }
        steps.append(("svc", clf))
    else:
        # Linear SVM
        # Use LinearSVC (no probability) or SVC(kernel='linear', probability=True)
        clf = SVC(kernel="linear", class_weight=class_weights, probability=True, random_state=args.seed)
        param_grid = {
            "svc__C": [0.01, 0.1, 1, 10, 100],
        }
        steps.append(("svc", clf))

    pipe = Pipeline(steps)

    # CV
    cv = StratifiedKFold(n_splits=args.cv, shuffle=True, random_state=args.seed)
    gs = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=args.n_jobs,
        refit=True,
        verbose=1,
    )
    gs.fit(X, y)
    print(f"\nBest params: {gs.best_params_}")
    print(f"Best CV ROC AUC: {gs.best_score_:.4f}")

    # Fit on full data (already done by refit=True). Get predictions
    best_model = gs.best_estimator_
    y_prob = best_model.predict_proba(X)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    # Metrics
    print("\n=== Classification Report (on training data; consider a hold-out test set) ===")
    print(classification_report(y, y_pred, target_names=["control", "patient"], digits=4))
    cm = confusion_matrix(y, y_pred)
    print("Confusion matrix:\n", cm)
    try:
        auc = roc_auc_score(y, y_prob)
        print(f"ROC AUC: {auc:.4f}")
    except ValueError:
        print("ROC AUC not available (only one class present).")

    # Save artifacts
    (args.outdir / "figs").mkdir(parents=True, exist_ok=True)
    (args.outdir / "models").mkdir(parents=True, exist_ok=True)

    # Save model
    model_path = args.outdir / "models" / "svm_roi_model.joblib"
    dump(best_model, model_path)
    with open(args.outdir / "training_meta.json", "w") as f:
        json.dump(
            {
                "best_params": gs.best_params_,
                "cv_auc": gs.best_score_,
                "kernel": args.kernel,
                "pca_components": args.pca,
                "roi_ids": roi_ids,
                "n_subjects": int(X.shape[0]),
                "n_voxels": int(X.shape[1]),
            },
            f,
            indent=2,
        )
    print(f"\nSaved model to: {model_path}")

    # Save per-subject predictions
    pred_table = np.column_stack([subject_ids, groups, y, y_prob, y_pred])
    header = "subject_id,group,true_label,prob_patient,pred_label"
    np.savetxt(args.outdir / "predictions.csv", pred_table, fmt="%s", delimiter=",", header=header, comments="")
    print(f"Saved predictions to: {args.outdir / 'predictions.csv'}")

    # Figures
    # 1) ROC curve
    try:
        RocCurveDisplay.from_predictions(y_true=y, y_pred=y_prob)
        plt.title("ROC curve (training data)\nNote: use a proper held-out set for unbiased evaluation")
        plt.tight_layout()
        plt.savefig(args.outdir / "figs" / "roc_curve.png", dpi=200)
        plt.close()
    except Exception as e:
        warnings.warn(f"Could not plot ROC: {e}")

    # 2) Confusion matrix
    try:
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["control", "patient"])
        disp.plot(values_format="d", cmap=None)
        plt.title("Confusion Matrix (training data)")
        plt.tight_layout()
        plt.savefig(args.outdir / "figs" / "confusion_matrix.png", dpi=200)
        plt.close()
    except Exception as e:
        warnings.warn(f"Could not plot confusion matrix: {e}")

    # Log any subjects with empty ROI intersection
    empty_vox = [sid for v, sid in zip(X_list, sid_list) if v.size == 0]
    if empty_vox:
        with open(args.outdir / "empty_roi_subjects.txt", "w") as f:
            f.write("\n".join(empty_vox))
        print(f"Warning: {len(empty_vox)} subject(s) had zero voxels in selected ROIs. See empty_roi_subjects.txt")


if __name__ == "__main__":
    main()
