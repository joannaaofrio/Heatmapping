#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError
from scipy.stats import gaussian_kde


# -------------------------
# IO
# -------------------------
def safe_read_csv(path: Path):
    try:
        df = pd.read_csv(path)
        if df is None or df.empty:
            return None
        return df
    except (FileNotFoundError, EmptyDataError):
        return None


# -------------------------
# EVENT EXTRACTION (depth-agnostic)
# Event = stable cluster in XY stream over time
# -------------------------
def extract_events_from_xy_stream(
    df: pd.DataFrame,
    x_col="x_mm",
    y_col="y_mm",
    t_col="t_sec",
    frame_col="frame",
    use_mask=True,          # if use_x/use_y exist, enforce them
    max_dt=0.8,
    R_mm=80.0,
    min_points=2,
    min_duration=0.0,
    max_std_mm=200.0,
):
    d = df.copy()

    # time fallback
    if t_col not in d.columns:
        if frame_col in d.columns:
            d[t_col] = d[frame_col].astype(float)
        else:
            return []

    needed = {x_col, y_col, t_col}
    if any(c not in d.columns for c in needed):
        return []

    d = d.dropna(subset=[x_col, y_col, t_col])

    if use_mask:
        if "use_x" in d.columns:
            d = d[d["use_x"].fillna(0).astype(int) == 1]
        if "use_y" in d.columns:
            d = d[d["use_y"].fillna(0).astype(int) == 1]

    if d.empty:
        return []

    sort_cols = [t_col] + ([frame_col] if frame_col in d.columns else [])
    d = d.sort_values(sort_cols).reset_index(drop=True)

    events = []
    cur = []
    cx = cy = None
    last_t = None

    def close_event(points):
        if not points:
            return
        pts = np.array([(p["x"], p["y"]) for p in points], dtype=float)
        t0, t1 = points[0]["t"], points[-1]["t"]
        dur = float(t1 - t0)

        if len(points) < min_points or dur < min_duration:
            return

        sx, sy = float(np.std(pts[:, 0])), float(np.std(pts[:, 1]))
        if max(sx, sy) > max_std_mm:
            return

        events.append({
            "x_mm": float(np.median(pts[:, 0])),
            "y_mm": float(np.median(pts[:, 1])),
            "t_start": float(t0),
            "t_end": float(t1),
            "n": int(len(points)),
        })

    for i in range(len(d)):
        x = float(d.at[i, x_col])
        y = float(d.at[i, y_col])
        t = float(d.at[i, t_col])

        if last_t is not None and (t - last_t) > max_dt:
            close_event(cur)
            cur = []
            cx = cy = None

        if not cur:
            cur = [{"x": x, "y": y, "t": t}]
            cx, cy = x, y
            last_t = t
            continue

        dist = float(np.hypot(x - cx, y - cy))
        if dist <= R_mm:
            cur.append({"x": x, "y": y, "t": t})
            cx = (cx * (len(cur) - 1) + x) / len(cur)
            cy = (cy * (len(cur) - 1) + y) / len(cur)
        else:
            close_event(cur)
            cur = [{"x": x, "y": y, "t": t}]
            cx, cy = x, y

        last_t = t

    close_event(cur)
    return events


# -------------------------
# KDE TRAINING
# -------------------------
def fit_kde_per_class(x, y, c, bw_method="scott", min_points=30, jitter_mm=0.5):
    """
    Fits gaussian_kde for each class on 2D data.
    Returns dict[class] -> gaussian_kde
    """
    models = {}
    classes = sorted(pd.unique(c).tolist())

    for cls in classes:
        mask = (c == cls)
        pts = np.column_stack([x[mask], y[mask]]).astype(float)
        n = pts.shape[0]

        if n < min_points:
            print(f"[WARN] class {cls}: only {n} points (<{min_points}), skipping")
            continue

        data = pts.T  # shape (2, n)
        try:
            kde = gaussian_kde(data, bw_method=bw_method)
        except np.linalg.LinAlgError:
            # jitter and retry
            data_j = data + np.random.normal(scale=jitter_mm, size=data.shape)
            kde = gaussian_kde(data_j, bw_method=bw_method)

        models[int(cls)] = kde

    if not models:
        raise RuntimeError("No KDE models were trained (not enough points per class).")

    return models


def predict_one_point(models, x_mm, y_mm):
    """
    Returns class with maximum KDE density for point (x,y).
    """
    p = np.array([[x_mm], [y_mm]], dtype=float)  # (2,1)
    best_cls = None
    best_score = -np.inf
    scores = {}
    for cls, kde in models.items():
        score = float(kde(p).item())
        cls = int(cls)
        scores[cls] = score
        if score > best_score:
            best_score = score
            best_cls = cls
    total = sum(scores.values())
    if total <= 0 or not np.isfinite(total):
        return best_cls, best_score, 0.0, []
    ranked = sorted([(c, 100.0 * s / total) for c, s in scores.items()], key=lambda x: x[1], reverse=True)
    best_pct = 100.0 * best_score / total

    return best_cls, best_score, best_pct, ranked


def dedupe_consecutive(seq):
    if not seq:
        return seq
    out = [seq[0]]
    for s in seq[1:]:
        if s != out[-1]:
            out.append(s)
    return out


# -------------------------
# MAIN
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", required=True)
    ap.add_argument("--trial_csv", nargs="+", required=True)

    ap.add_argument("--x_col", default="x_mm")
    ap.add_argument("--y_col", default="y_mm")
    ap.add_argument("--class_col", default="class")

    ap.add_argument("--bw", default="scott")          # scott / silverman / float
    ap.add_argument("--min_points", type=int, default=30)

    # event extraction params
    ap.add_argument("--use_mask", action="store_true", help="use use_x/use_y if present")
    ap.add_argument("--max_dt", type=float, default=0.8)
    ap.add_argument("--R_mm", type=float, default=80.0)
    ap.add_argument("--min_event_points", type=int, default=2)
    ap.add_argument("--min_duration", type=float, default=0.0)
    ap.add_argument("--max_std_mm", type=float, default=200.0)

    ap.add_argument("--no_dedupe", action="store_true")
    args = ap.parse_args()

    train_df = safe_read_csv(Path(args.train_csv))
    if train_df is None:
        raise SystemExit(f"[ERROR] Could not read training CSV: {args.train_csv}")

    needed = {args.x_col, args.y_col, args.class_col}
    missing = [c for c in needed if c not in train_df.columns]
    if missing:
        raise SystemExit(f"[ERROR] Training CSV missing columns: {missing}")

    train_df = train_df.dropna(subset=[args.x_col, args.y_col, args.class_col]).copy()
    train_df[args.class_col] = train_df[args.class_col].astype(int)

    x_tr = train_df[args.x_col].to_numpy(dtype=float)
    y_tr = train_df[args.y_col].to_numpy(dtype=float)
    c_tr = train_df[args.class_col].to_numpy(dtype=int)

    classes = sorted(train_df[args.class_col].unique().tolist())
    print(f"[TRAIN] loaded {len(train_df)} points from {args.train_csv}, classes={classes}")

    # parse bw
    bw = args.bw
    try:
        bw = float(bw)
    except ValueError:
        pass

    models = fit_kde_per_class(x_tr, y_tr, c_tr, bw_method=bw, min_points=args.min_points)
    print(f"[TRAIN] trained KDEs for classes: {sorted(models.keys())} (bw={args.bw})")

    event_params = dict(
        x_col=args.x_col,
        y_col=args.y_col,
        use_mask=args.use_mask,
        max_dt=args.max_dt,
        R_mm=args.R_mm,
        min_points=args.min_event_points,
        min_duration=args.min_duration,
        max_std_mm=args.max_std_mm,
    )

    for t in args.trial_csv:
        p = Path(t)
        df = safe_read_csv(p)
        if df is None:
            print(f"[TRIAL] {p.name} -> grabbed=[] (missing/empty)")
            continue

        events = extract_events_from_xy_stream(df, **event_params)
        preds = []
        for e in events:
            cls, score, pct, ranked = predict_one_point(models, e["x_mm"], e["y_mm"])
            preds.append(int(cls))

            print(f"  drink {cls}: {pct:.1f}%")


        if (not args.no_dedupe) and preds:
            preds = dedupe_consecutive(preds)

        print(f"[TRIAL] {p.name} -> grabbed={preds}")


if __name__ == "__main__":
    main()
