#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError

from scipy.stats import gaussian_kde


def safe_read_csv(path: Path):
    try:
        df = pd.read_csv(path)
        if df is None or df.empty:
            return None
        return df
    except (FileNotFoundError, EmptyDataError):
        return None


def extract_touch_events_xy(
    df: pd.DataFrame,
    x_col="x_mm",
    y_col="y_mm",
    time_col="t_sec",
    frame_col="frame",
    touch_col="grab_like",
    gap_s=0.25,
    min_frames=2,
):
    """
    Returns Nx2 numpy array of event centroids (x_mm,y_mm).
    1 event = contiguous run of touch_col==1 frames.
    """
    required = {x_col, y_col, time_col, frame_col, touch_col}
    missing = [c for c in required if c not in df.columns]
    if missing:
        return np.zeros((0, 2), dtype=float)

    d = df.copy()
    d[touch_col] = d[touch_col].fillna(0).astype(int)
    d = d[d[touch_col] == 1].dropna(subset=[x_col, y_col])

    if d.empty:
        return np.zeros((0, 2), dtype=float)

    d = d.sort_values([time_col, frame_col]).reset_index(drop=True)

    dt = d[time_col].diff().fillna(0.0)
    dfm = d[frame_col].diff().fillna(1.0)
    is_break = (dfm > 1) | (dt > gap_s)
    d["event_id"] = is_break.cumsum()

    pts = []
    for _, g in d.groupby("event_id"):
        if len(g) < min_frames:
            continue
        x = float(np.median(g[x_col].to_numpy()))
        y = float(np.median(g[y_col].to_numpy()))
        pts.append((x, y))

    if not pts:
        return np.zeros((0, 2), dtype=float)
    return np.array(pts, dtype=float)


def train_kdes_from_class_logs(
    class_logs,
    x_col="x_mm",
    y_col="y_mm",
    time_col="t_sec",
    frame_col="frame",
    touch_col="grab_like",
    gap_s=0.25,
    min_frames=2,
    bw="scott",
):
    """
    class_logs: list of (class_id:int, path:Path)
    Returns: dict[class_id] -> gaussian_kde
    """
    kdes = {}
    counts = {}

    for cid, path in class_logs:
        df = safe_read_csv(path)
        if df is None:
            print(f"[WARN][TRAIN] {path} missing/empty -> skip")
            continue

        events_xy = extract_touch_events_xy(
            df,
            x_col=x_col, y_col=y_col,
            time_col=time_col, frame_col=frame_col,
            touch_col=touch_col,
            gap_s=gap_s, min_frames=min_frames
        )

        if events_xy.shape[0] < 2:
            print(f"[WARN][TRAIN] {path} events={events_xy.shape[0]} (<2) -> skip")
            continue

        # KDE expects shape (d, n)
        data = events_xy.T
        kdes[cid] = gaussian_kde(data, bw_method=bw)
        counts[cid] = events_xy.shape[0]
        print(f"[OK][TRAIN] class={cid} file={path.name} events={events_xy.shape[0]}")

    class_ids = sorted(kdes.keys())
    if not class_ids:
        raise SystemExit("[ERROR] No KDEs trained. Check touch_col / logs / columns.")

    print(f"[TRAIN] trained KDEs for classes: {class_ids} (bw={bw})")
    return kdes, class_ids, counts


def classify_events_in_trial(
    kdes, class_ids, trial_path: Path,
    x_col="x_mm", y_col="y_mm",
    time_col="t_sec", frame_col="frame",
    touch_col="grab_like",
    gap_s=0.25, min_frames=2,
    dedupe_consecutive=True,
):
    df = safe_read_csv(trial_path)
    if df is None:
        return []

    events_xy = extract_touch_events_xy(
        df,
        x_col=x_col, y_col=y_col,
        time_col=time_col, frame_col=frame_col,
        touch_col=touch_col,
        gap_s=gap_s, min_frames=min_frames
    )
    if events_xy.shape[0] == 0:
        return []

    preds = []
    for (x, y) in events_xy:
        pt = np.array([[x], [y]])  # (2,1)
        best_c = None
        best_log = -np.inf
        for cid in class_ids:
            dens = float(kdes[cid](pt)[0])
            logd = np.log(dens + 1e-12)
            if logd > best_log:
                best_log = logd
                best_c = cid
        preds.append(int(best_c))

    if dedupe_consecutive and preds:
        out = [preds[0]]
        for p in preds[1:]:
            if p != out[-1]:
                out.append(p)
        preds = out

    return preds


def parse_class_logs(args):
    """
    If user gives --train_logs log_1.csv log_2.csv ...,
    infer class_id from filename like log_7.csv -> 7.
    """
    out = []
    for s in args.train_logs:
        p = Path(s)
        stem = p.stem  # log_7
        cid = None
        # try to parse trailing number
        parts = stem.split("_")
        if parts and parts[-1].isdigit():
            cid = int(parts[-1])
        if cid is None:
            raise SystemExit(f"[ERROR] Cannot infer class from filename: {p.name} (expected log_<id>.csv)")
        out.append((cid, p))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", nargs="+", required=True,
                    help="Training logs, e.g. log_1.csv ... log_16.csv (class inferred from filename)")
    ap.add_argument("--trial_csv", nargs="+", required=True,
                    help="Trial logs, e.g. log_11.csv log_12.csv ...")
    ap.add_argument("--touch_col", type=str, default="grab_like",
                    help="Touch indicator column (grab_like or past_shelf)")
    ap.add_argument("--gap_s", type=float, default=0.25)
    ap.add_argument("--min_frames", type=int, default=2)
    ap.add_argument("--bw", type=str, default="scott", help="KDE bandwidth (scott or silverman or float)")
    ap.add_argument("--no_dedupe", action="store_true", help="Do not dedupe consecutive identical preds")
    args = ap.parse_args()

    # allow numeric bandwidth too
    bw = args.bw
    try:
        bw = float(bw)
    except ValueError:
        pass

    class_logs = parse_class_logs(args)
    kdes, class_ids, _counts = train_kdes_from_class_logs(
        class_logs,
        touch_col=args.touch_col,
        gap_s=args.gap_s,
        min_frames=args.min_frames,
        bw=bw,
    )

    for t in args.trial_csv:
        tpath = Path(t)
        preds = classify_events_in_trial(
            kdes, class_ids, tpath,
            touch_col=args.touch_col,
            gap_s=args.gap_s,
            min_frames=args.min_frames,
            dedupe_consecutive=(not args.no_dedupe),
        )
        print(f"[TRIAL] {tpath.name} -> grabbed={preds}")


if __name__ == "__main__":
    main()
