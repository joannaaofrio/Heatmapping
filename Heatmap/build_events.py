#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError

def safe_read_csv(path: Path):
    try:
        df = pd.read_csv(path)
        if df is None or df.empty:
            return None
        return df
    except (FileNotFoundError, EmptyDataError):
        return None

def extract_touch_events_xy(df, touch_col="grab_like", gap_s=0.25, min_frames=2):
    req = {"x_mm","y_mm","t_sec","frame",touch_col}
    if any(c not in df.columns for c in req):
        return np.zeros((0,2))

    d = df.copy()
    d[touch_col] = d[touch_col].fillna(0).astype(int)
    d = d[d[touch_col] == 1].dropna(subset=["x_mm","y_mm"])
    if d.empty:
        return np.zeros((0,2))

    d = d.sort_values(["t_sec","frame"]).reset_index(drop=True)
    dt = d["t_sec"].diff().fillna(0.0)
    dfm = d["frame"].diff().fillna(1.0)
    d["event_id"] = ((dfm > 1) | (dt > gap_s)).cumsum()

    pts = []
    for _, g in d.groupby("event_id"):
        if len(g) < min_frames:
            continue
        pts.append((float(np.median(g["x_mm"])), float(np.median(g["y_mm"]))))

    return np.array(pts) if pts else np.zeros((0,2))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_logs", nargs="+", required=True, help="log_1.csv ... log_16.csv")
    ap.add_argument("--out", default="train_events.csv")
    ap.add_argument("--touch_col", default="grab_like")
    ap.add_argument("--gap_s", type=float, default=0.25)
    ap.add_argument("--min_frames", type=int, default=2)
    args = ap.parse_args()

    rows = []
    for p in args.train_logs:
        path = Path(p)
        stem = path.stem
        parts = stem.split("_")
        if not parts or not parts[-1].isdigit():
            print(f"[WARN] cannot infer class from {path.name} -> skip")
            continue
        cid = int(parts[-1])

        df = safe_read_csv(path)
        if df is None:
            print(f"[WARN] {path.name} missing/empty -> 0 events")
            continue

        ev = extract_touch_events_xy(df, touch_col=args.touch_col, gap_s=args.gap_s, min_frames=args.min_frames)
        for (x,y) in ev:
            rows.append({"x_mm": x, "y_mm": y, "class": cid})

        print(f"[OK] {path.name}: events={len(ev)}")

    out_df = pd.DataFrame(rows)
    out_df.to_csv(args.out, index=False)
    print(f"[DONE] wrote {len(out_df)} rows -> {args.out}")

if __name__ == "__main__":
    main()
