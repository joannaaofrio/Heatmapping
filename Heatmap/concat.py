#!/usr/bin/env python3
import argparse
from pathlib import Path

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


def infer_class_from_name(p: Path) -> int:
    stem = p.stem  # log_7
    parts = stem.split("_")
    if not parts or not parts[-1].isdigit():
        raise SystemExit(f"[ERROR] Cannot infer class from filename: {p.name} (expected log_<id>.csv)")
    return int(parts[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="train.csv")
    ap.add_argument("--pattern", default="log_*.csv", help="glob pattern for logs")
    ap.add_argument("--x_col", default="x_mm")
    ap.add_argument("--y_col", default="y_mm")
    ap.add_argument("--use_mask", action="store_true", help="if use_x/use_y exist, keep only rows where both are 1")
    args = ap.parse_args()

    folder = Path(".")
    files = sorted(folder.glob(args.pattern))

    if not files:
        raise SystemExit(f"[ERROR] No files matched pattern: {args.pattern}")

    dfs = []
    for f in files:
        cid = None
        try:
            cid = infer_class_from_name(f)
        except SystemExit:
            # ignore non log_<id>.csv files matched by pattern
            continue

        df = safe_read_csv(f)
        if df is None:
            print(f"[WARN] {f.name} empty/missing -> skip")
            continue

        if args.x_col not in df.columns or args.y_col not in df.columns:
            print(f"[WARN] {f.name} missing {args.x_col}/{args.y_col} -> skip")
            continue

        df = df.dropna(subset=[args.x_col, args.y_col]).copy()

        if args.use_mask and ("use_x" in df.columns) and ("use_y" in df.columns):
            df = df[(df["use_x"].fillna(0).astype(int) == 1) & (df["use_y"].fillna(0).astype(int) == 1)]

        df = df[[args.x_col, args.y_col]].copy()
        df["class"] = cid
        dfs.append(df)

        print(f"[OK] {f.name}: rows={len(df)} class={cid}")

    if not dfs:
        raise SystemExit("[ERROR] No training rows collected.")

    out_df = pd.concat(dfs, ignore_index=True)
    out_path = folder / args.out
    out_df.to_csv(out_path, index=False)
    print(f"[DONE] wrote {len(out_df)} rows -> {out_path}")


if __name__ == "__main__":
    main()
