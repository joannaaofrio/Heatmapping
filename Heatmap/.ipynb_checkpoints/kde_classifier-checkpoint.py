# kde_drink_classifier.py
# Train one Gaussian KDE per class (drink zone) on (x_mm, y_mm),
# then classify a new trial CSV by scoring it against each class KDE and
# returning ONE predicted drink (argmax average log-likelihood).

import os
import json
import argparse
import numpy as np
import pandas as pd

try:
    from scipy.stats import gaussian_kde
except Exception as e:
    raise SystemExit(
        "scipy is required for gaussian_kde. Install with: pip install scipy\n"
        f"Import error: {e}"
    )

# ----------------------------
# Loading + cleaning
# ----------------------------
def load_xy_csv(path, x_col="x_mm", y_col="y_mm", clip=True, clip_pct=0.5):
    df = pd.read_csv(path)

    # tolerate extra spaces / weird column names
    cols = {c.strip(): c for c in df.columns}
    if x_col not in cols or y_col not in cols:
        raise ValueError(
            f"{path}: missing required columns '{x_col}' and/or '{y_col}'. "
            f"Found: {list(df.columns)}"
        )

    x = pd.to_numeric(df[cols[x_col]], errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(df[cols[y_col]], errors="coerce").to_numpy(dtype=float)

    # keep only rows where BOTH are valid
    m = np.isfinite(x) & np.isfinite(y)
    x = x[m]
    y = y[m]

    # optional: drop extreme junk, BUT KEEP PAIRS (single joint mask)
    if clip and x.size >= 20:
        x_lo, x_hi = np.percentile(x, [clip_pct, 100.0 - clip_pct])
        y_lo, y_hi = np.percentile(y, [clip_pct, 100.0 - clip_pct])
        m2 = (x >= x_lo) & (x <= x_hi) & (y >= y_lo) & (y <= y_hi)
        x = x[m2]
        y = y[m2]

    return x, y



def load_train_csv(path, x_col="x_mm", y_col="y_mm", class_col="class"):
    df = pd.read_csv(path)
    cols = {c.strip(): c for c in df.columns}

    need = [x_col, y_col, class_col]
    missing = [c for c in need if c not in cols]
    if missing:
        raise ValueError(
            f"{path}: missing required columns {missing}. Found: {list(df.columns)}"
        )

    x = pd.to_numeric(df[cols[x_col]], errors="coerce")
    y = pd.to_numeric(df[cols[y_col]], errors="coerce")
    c = pd.to_numeric(df[cols[class_col]], errors="coerce")

    m = x.notna() & y.notna() & c.notna()
    x = x[m].astype(float).to_numpy()
    y = y[m].astype(float).to_numpy()
    c = c[m].astype(int).to_numpy()

    return x, y, c


# ----------------------------
# KDE training
# ----------------------------
def fit_kde_per_class(x, y, c, bw_method="scott", min_points=30):
    """
    Returns dict: class_id -> gaussian_kde
    """
    models = {}
    meta = {}

    classes = np.unique(c)
    for cls in classes:
        idx = np.where(c == cls)[0]
        if idx.size < min_points:
            print(f"[WARN] class {cls}: only {idx.size} points (<{min_points}), skipping")
            continue

        data = np.vstack([x[idx], y[idx]])  # shape (2, N)
        kde = gaussian_kde(data, bw_method=bw_method)
        models[int(cls)] = kde
        meta[int(cls)] = {"n_points": int(idx.size)}

    if not models:
        raise RuntimeError("No KDE models were trained (not enough points per class).")

    return models, meta


# ----------------------------
# Scoring / prediction
# ----------------------------
def score_trial_avg_loglik(kde, x, y, eps=1e-300):
    """
    Average log-likelihood under KDE. Higher is better.
    """
    pts = np.vstack([x, y])  # (2, N)
    dens = kde.evaluate(pts)  # (N,)
    dens = np.maximum(dens, eps)
    return float(np.mean(np.log(dens)))


def predict_trial(models, x, y):
    """
    Returns:
      pred_class (int),
      scores dict {class: avg_loglik},
      margin (top1 - top2)
    """
    scores = {}
    for cls, kde in models.items():
        scores[cls] = score_trial_avg_loglik(kde, x, y)

    # pick argmax score
    sorted_items = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    pred = int(sorted_items[0][0])

    if len(sorted_items) >= 2:
        margin = float(sorted_items[0][1] - sorted_items[1][1])
    else:
        margin = float("inf")

    return pred, scores, margin


# ----------------------------
# Simple persistence (optional)
# ----------------------------
def save_models_npz(models, meta, out_npz="kde_models.npz", out_meta="kde_meta.json"):
    """
    gaussian_kde objects aren’t nicely np.save-able.
    So we save *training points per class* so you can rebuild models later.
    If you want full pickling, we can do that too (pickle), but this is safer.
    """
    # We cannot recover gaussian_kde from only meta; we need the original data.
    # If you want rebuild-able models, pass in original per-class arrays and save them.
    raise NotImplementedError(
        "To persist KDEs robustly, save the per-class training points and rebuild.\n"
        "If you want a pickle-based save/load, tell me and I’ll give you that version."
    )


# ----------------------------
# CLI
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", required=True, help="Training CSV with x_mm,y_mm,class")
    ap.add_argument("--trial_csv", nargs="+", required=True, help="One or more trial CSVs with x_mm,y_mm")
    ap.add_argument("--x_col", default="x_mm")
    ap.add_argument("--y_col", default="y_mm")
    ap.add_argument("--class_col", default="class")
    ap.add_argument("--bw", default="scott", help="Bandwidth: 'scott', 'silverman', or float like 0.3")
    ap.add_argument("--min_points", type=int, default=30, help="Min points per class to train KDE")
    args = ap.parse_args()

    bw = args.bw
    # allow numeric bw
    try:
        bw = float(bw)
    except ValueError:
        pass

    # load training
    x_tr, y_tr, c_tr = load_train_csv(args.train_csv, args.x_col, args.y_col, args.class_col)
    print(f"[TRAIN] loaded {x_tr.size} points from {args.train_csv}, classes={sorted(set(c_tr.tolist()))}")

    # train models
    models, meta = fit_kde_per_class(x_tr, y_tr, c_tr, bw_method=bw, min_points=args.min_points)
    print(f"[TRAIN] trained KDEs for classes: {sorted(models.keys())}  (bw={args.bw})")

    # predict each trial
    for tpath in args.trial_csv:
        x, y = load_xy_csv(tpath, args.x_col, args.y_col)

        if x.size < 5:
            print(f"[TRIAL] {tpath}: only {x.size} usable points -> cannot classify reliably")
            continue

        pred, scores, margin = predict_trial(models, x, y)

        # pretty print top-5 classes
        top = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:5]
        top_str = ", ".join([f"{k}:{v:.3f}" for k, v in top])

        print(f"\n[TRIAL] {tpath}")
        print(f"  usable points: {x.size}")
        print(f"  PREDICTED drink/class: {pred}")
        print(f"  confidence margin (top1-top2): {margin:.3f}  (bigger = more confident)")
        print(f"  top scores (avg loglik): {top_str}")


if __name__ == "__main__":
    main()