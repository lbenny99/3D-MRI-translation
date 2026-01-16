#!/usr/bin/env python3
# viz_from_subject_clusters_and_clinical.py
# Visualize clustering from subject_clusters.csv and (optionally) assess clinical metrics.
# - Detects PC columns and label columns (KMeans, Spectral)
# - 2D & 3D scatters, best-separating PCs, cluster sizes
# - If both label sets: confusion matrix + ARI/NMI
# - Clinical CSV: auto-detects participant_id/subject, aligns by normalized IDs
#   * Finds MOCA and UPDRS parts I–IV, builds UPDRS_Total if possible (else UPDRS_III)
#   * Kruskal–Wallis across clusters (+ epsilon^2 effect size), BH-FDR across variables
#   * Per-cluster distribution plots (box + jitter)

import argparse, os, re, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from sklearn.metrics import (
    silhouette_score, calinski_harabasz_score, davies_bouldin_score,
    adjusted_rand_score, normalized_mutual_info_score, confusion_matrix
)
from scipy.stats import f_oneway, kruskal

# ------------- Helpers -------------
def find_pc_columns(df):
    pcs = []
    for c in df.columns:
        m = re.match(r'^\s*[Pp][Cc]\s*(\d+)\s*$', str(c))
        if m:
            pcs.append((int(m.group(1)), c))
    pcs.sort(key=lambda t: t[0])
    return [c for _, c in pcs]

def find_label_columns(df):
    cand = {}
    # Typical names from your pipeline
    for c in df.columns:
        cl = str(c).lower()
        if "kmeans" in cl and "cluster" in cl or cl.startswith("cluster_kmeans") or "kmeans" in cl:
            cand.setdefault("kmeans", c)
        if "spectral" in cl and "cluster" in cl or cl.startswith("cluster_spectral") or "spectral" in cl:
            cand.setdefault("spectral", c)
    # Fallback single "cluster"
    if "kmeans" not in cand and "cluster" in df.columns:
        cand["kmeans"] = "cluster"
    return cand

def compute_metrics(X, labels):
    labels = np.asarray(labels)
    uniq = np.unique(labels)
    if len(uniq) < 2:
        return {"n_clusters": int(len(uniq))}
    return {
        "n_clusters": int(len(uniq)),
        "silhouette": float(silhouette_score(X, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
        "davies_bouldin": float(davies_bouldin_score(X, labels))
    }

def cluster_sizes(labels):
    s = pd.Series(labels).value_counts().sort_index()
    return pd.DataFrame({"cluster": s.index.astype(int), "count": s.values, "frac": s.values/s.values.sum()})

def best_separation_pcs(X, labels):
    k = X.shape[1]
    F = np.full(k, np.nan, dtype=float)
    labels = np.asarray(labels)
    uniq = np.unique(labels)
    for j in range(k):
        groups = [X[labels == c, j] for c in uniq]
        if any(len(g) < 2 for g in groups):
            continue
        f, _ = f_oneway(*groups)
        F[j] = f
    order = np.argsort(-np.nan_to_num(F))
    if k == 1:
        return 0, 0, F
    return order[0], order[1], F

def plot_scatter_2d(X, labels, idx_a, idx_b, title, outpath, xlabel=None, ylabel=None):
    plt.figure(figsize=(6,5))
    plt.scatter(X[:, idx_a], X[:, idx_b], c=labels, s=30, alpha=0.9)
    plt.xlabel(xlabel or f"PC{idx_a+1}"); plt.ylabel(ylabel or f"PC{idx_b+1}")
    plt.title(title)
    plt.tight_layout(); plt.savefig(outpath, dpi=160); plt.close()

def plot_scatter_3d(X, labels, idxs, title, outpath):
    fig = plt.figure(figsize=(7,6))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(X[:, idxs[0]], X[:, idxs[1]], X[:, idxs[2]], c=labels, s=18, alpha=0.9, depthshade=True)
    ax.set_xlabel(f"PC{idxs[0]+1}"); ax.set_ylabel(f"PC{idxs[1]+1}"); ax.set_zlabel(f"PC{idxs[2]+1}")
    ax.set_title(title)
    plt.tight_layout(); plt.savefig(outpath, dpi=160); plt.close()

def plot_sizes_bar(df_sizes, title, outpath):
    plt.figure(figsize=(6,4))
    x = np.arange(len(df_sizes))
    plt.bar(x, df_sizes["count"].values)
    plt.xticks(x, [str(c) for c in df_sizes["cluster"].values])
    plt.xlabel("Cluster"); plt.ylabel("Count")
    plt.title(title)
    ax = plt.gca(); ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    plt.tight_layout(); plt.savefig(outpath, dpi=160); plt.close()

def plot_confusion(cm, title, outpath):
    plt.figure(figsize=(5.2,4.6))
    plt.imshow(cm, interpolation='nearest', aspect='auto')
    plt.title(title); plt.xlabel("Spectral labels"); plt.ylabel("KMeans labels")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha='center', va='center')
    plt.colorbar()
    plt.tight_layout(); plt.savefig(outpath, dpi=160); plt.close()

# --- Clinical helpers ---
def normalize_id(x: str) -> str:
    s = str(x).strip().lower()
    s = re.sub(r'^sub[-_ ]*', '', s)
    s = re.sub(r'[^a-z0-9]+', '', s)
    return s

def detect_id_col(df):
    if "participant_id" in df.columns: return "participant_id"
    if "subject" in df.columns: return "subject"
    # try case-insensitive
    for c in df.columns:
        if str(c).lower() in ("participant_id","subject"):
            return c
    return None

def find_moca_column(df: pd.DataFrame) -> str | None:
    cands = [c for c in df.columns if 'moca' in str(c).lower()]
    for pref in ['moca_total', 'total_moca', 'moca score', 'moca']:
        for c in cands:
            if pref in str(c).lower():
                return c
    return cands[0] if cands else None

def find_updrs_parts(df: pd.DataFrame) -> dict:
    parts = {}
    roman_map = {'i':1, 'ii':2, 'iii':3, 'iv':4}
    for c in df.columns:
        cl = str(c).lower()
        if 'updrs' not in cl: continue
        m = re.search(r'part\s*[_\-\s]*(\d|i{1,3}|iv)\b', cl) or \
            re.search(r'(?:^|[_\W])updrs[_\-\s]*(\d|i{1,3}|iv)\b', cl) or \
            re.search(r'\b(i{1,3}|iv)\b', cl)
        token = m.group(1) if m else None
        if token:
            part = int(token) if token.isdigit() else roman_map.get(token, None)
            if part in (1,2,3,4) and part not in parts:
                parts[part] = c
    return parts

def bh_fdr(pvals, alpha=0.05):
    p = np.array(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    thresh = alpha * (np.arange(1, m+1) / m)
    passed = ranked <= thresh
    max_i = np.where(passed)[0].max()+1 if passed.any() else 0
    crit = thresh[max_i-1] if max_i>0 else None
    sig = p <= (crit if crit is not None else -1)
    # return in original order
    sig_back = np.zeros_like(sig, dtype=bool)
    sig_back[order] = sig
    return sig_back, crit

def plot_box_scatter(values, labels, title, ylabel, outpath):
    # values, labels are 1D arrays aligned on same subjects (subset ok)
    vals = np.asarray(values); labs = np.asarray(labels)
    ok = np.isfinite(vals)
    vals = vals[ok]; labs = labs[ok]
    uniq = np.sort(np.unique(labs))
    data = [vals[labs==c] for c in uniq]
    plt.figure(figsize=(6.2,4.2))
    bp = plt.boxplot(data, labels=[str(int(c)) for c in uniq], showfliers=False)
    # jittered points
    for i, g in enumerate(data, start=1):
        x = np.random.normal(loc=i, scale=0.05, size=g.size)
        plt.scatter(x, g, s=12, alpha=0.6)
    plt.xlabel("Cluster"); plt.ylabel(ylabel); plt.title(title)
    plt.tight_layout(); plt.savefig(outpath, dpi=160); plt.close()

# ------------- Main -------------
def main():
    ap = argparse.ArgumentParser(description="Visualize clustering (subject_clusters.csv) and assess clinical metrics.")
    ap.add_argument("--csv", required=True, help="Path to subject_clusters.csv")
    ap.add_argument("--outdir", required=True, help="Output directory")
    ap.add_argument("--clinical", default=None, help="Path to clinical CSV (optional)")
    ap.add_argument("--label", choices=["kmeans","spectral","both"], default="both",
                    help="Which label set(s) to analyze/plot")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    df = pd.read_csv(args.csv)
    if "subject" not in df.columns:
        raise ValueError("subject_clusters.csv must contain a 'subject' column.")

    # PCs & X matrix
    pc_cols = find_pc_columns(df)
    if not pc_cols:
        raise ValueError("No PC columns found (expected PC1, PC2, ...).")
    X = df[pc_cols].values

    # Labels present?
    labels_found = find_label_columns(df)
    do_kmeans = (args.label in ["kmeans","both"]) and ("kmeans" in labels_found)
    do_spectral = (args.label in ["spectral","both"]) and ("spectral" in labels_found)
    if not (do_kmeans or do_spectral):
        raise ValueError("No clustering label columns found (e.g., 'cluster_kmeans', 'cluster_spectral_samek').")

    summary = {"pc_columns": pc_cols, "n_subjects": int(X.shape[0]), "n_pcs_available": int(X.shape[1])}

    # ----- Process each label set -----
    def process_labelset(name, colname):
        labels = df[colname].values
        sizes = cluster_sizes(labels)
        sizes.to_csv(os.path.join(args.outdir, f"cluster_sizes_{name}.csv"), index=False)
        met = compute_metrics(X, labels); summary[f"{name}_metrics"] = met

        # 2D PC1 vs PC2
        if X.shape[1] >= 2:
            plot_scatter_2d(X, labels, 0, 1,
                title=f"PCA (PC1 vs PC2) — {name}",
                outpath=os.path.join(args.outdir, f"pca_scatter_pc1_pc2_{name}.png"))

        # 3D PC1–3
        if X.shape[1] >= 3:
            plot_scatter_3d(X, labels, (0,1,2),
                title=f"PCA 3D (PC1,PC2,PC3) — {name}",
                outpath=os.path.join(args.outdir, f"pca_scatter3d_{name}.png"))

        # Best-separating PCs
        pa, pb, F = best_separation_pcs(X, labels)
        pd.DataFrame({"pc": np.arange(1, len(F)+1), "F_stat": F}).to_csv(
            os.path.join(args.outdir, f"pc_separation_anova_{name}.csv"), index=False
        )
        plot_scatter_2d(X, labels, pa, pb,
            title=f"PCA scores on best-separating PCs — {name}",
            outpath=os.path.join(args.outdir, f"pca_scatter_best_sep_{name}.png"),
            xlabel=f"PC{pa+1}", ylabel=f"PC{pb+1}")

        # Cluster sizes bar
        plot_sizes_bar(sizes, title=f"Cluster sizes — {name}",
            outpath=os.path.join(args.outdir, f"cluster_sizes_{name}.png"))

        return labels

    labels_km = process_labelset("kmeans", labels_found["kmeans"]) if do_kmeans else None
    labels_sp = process_labelset("spectral", labels_found["spectral"]) if do_spectral else None

    # Agreement if both
    if do_kmeans and do_spectral:
        km = labels_km; sp = labels_sp
        km_u = np.unique(km); sp_u = np.unique(sp)
        km_map = {v:i for i,v in enumerate(km_u)}
        sp_map = {v:i for i,v in enumerate(sp_u)}
        km_i = np.vectorize(km_map.get)(km)
        sp_i = np.vectorize(sp_map.get)(sp)
        cm = confusion_matrix(km_i, sp_i, labels=np.arange(len(sp_u)))
        plot_confusion(cm, title="KMeans vs Spectral — Confusion Matrix",
                       outpath=os.path.join(args.outdir, "confusion_kmeans_vs_spectral.png"))
        summary["label_agreement"] = {
            "adjusted_rand_index": float(adjusted_rand_score(km, sp)),
            "normalized_mutual_info": float(normalized_mutual_info_score(km, sp))
        }

    # ----- Clinical analysis (optional) -----
    if args.clinical:
        clin_raw = pd.read_csv(args.clinical)
        id_col = detect_id_col(clin_raw)
        if not id_col:
            raise ValueError("Clinical CSV must have 'participant_id' or 'subject'.")
        clin_raw = clin_raw.rename(columns={id_col: "subject"})
        clin_raw["subject_norm"] = clin_raw["subject"].apply(normalize_id)

        # Normalize subject IDs from clusters
        sub_norm = [normalize_id(s) for s in df["subject"].values]
        df["_subject_norm"] = sub_norm

        clin = clin_raw.set_index("subject_norm").reindex(df["_subject_norm"])
        matched = clin["subject"].notna().sum()
        print(f"Clinical alignment: matched {matched}/{len(df)} rows by normalized ID.")

        # Detect variables
        moca_col = find_moca_column(clin)
        up_parts = find_updrs_parts(clin)
        variables = []
        if moca_col:
            variables.append(("MOCA", pd.to_numeric(clin[moca_col], errors="coerce").values, "MOCA"))
        if all(p in up_parts for p in (1,2,3,4)):
            up_total = (pd.to_numeric(clin[up_parts[1]], errors='coerce') +
                        pd.to_numeric(clin[up_parts[2]], errors='coerce') +
                        pd.to_numeric(clin[up_parts[3]], errors='coerce') +
                        pd.to_numeric(clin[up_parts[4]], errors='coerce'))
            variables.append(("UPDRS_Total", up_total.values, "UPDRS Total"))
        elif 3 in up_parts:
            variables.append(("UPDRS_III", pd.to_numeric(clin[up_parts[3]], errors='coerce').values, "UPDRS III"))

        # For each label set, run stats
        def clinical_for_labels(name, labels):
            if labels is None: return
            rows = []
            pvals = []
            varnames = []
            for key, arr, pretty in variables:
                vals = pd.to_numeric(arr, errors="coerce").values
                ok = np.isfinite(vals)
                labs = np.asarray(labels)
                vals = vals[ok]; labs_ok = labs[ok]
                uniq = np.unique(labs_ok)
                if len(uniq) < 2: continue
                groups = [vals[labs_ok==c] for c in uniq]
                groups = [g for g in groups if g.size>0]
                if len(groups) < 2: continue

                H, p = kruskal(*groups)
                n = int(vals.size); k = int(len(uniq))
                eps2 = float((H - k + 1) / (n - k)) if (n - k) > 0 else np.nan  # Kruskal epsilon^2

                # per-cluster summaries
                for c in uniq:
                    g = vals[labs_ok==c]
                    rows.append({
                        "labels": name, "variable": key, "variable_pretty": pretty,
                        "cluster": int(c), "n": int(g.size),
                        "median": float(np.median(g)), "mean": float(np.mean(g)),
                        "kruskal_H": float(H), "p_value": float(p), "epsilon2": eps2
                    })
                pvals.append(p); varnames.append(key)

                # Plot distribution
                plot_box_scatter(arr, labels, title=f"{pretty} by cluster — {name}",
                                 ylabel=pretty,
                                 outpath=os.path.join(args.outdir, f"clinical_{key}_{name}.png"))

            # FDR across variables (within this label set)
            if pvals:
                sig, crit = bh_fdr(pvals, alpha=0.05)
                fdr_map = {varnames[i]: bool(sig[i]) for i in range(len(varnames))}
                for r in rows:
                    r["fdr_sig_0.05"] = fdr_map.get(r["variable"], False)
                    r["bh_threshold"] = float(crit) if crit is not None else None
                pd.DataFrame(rows).to_csv(os.path.join(args.outdir, f"clinical_associations_{name}.csv"), index=False)

        if do_kmeans:  clinical_for_labels("kmeans", labels_km)
        if do_spectral: clinical_for_labels("spectral", labels_sp)

        # Missingness report
        miss = {"moca_col": moca_col, "updrs_parts_found": list(up_parts.keys())}
        with open(os.path.join(args.outdir, "clinical_alignment.json"), "w") as f:
            json.dump({"matched": int(matched), "n_total": int(len(df)), **miss}, f, indent=2)

    # Save summary JSON
    with open(os.path.join(args.outdir, "viz_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("Saved outputs to:", os.path.abspath(args.outdir))
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
