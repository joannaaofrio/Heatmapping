import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

def new_name(prefix="heat_hex", ext=".png"):
    i = 1
    while os.path.exists(f"{prefix}_{i}{ext}"):
        i += 1
    return f"{prefix}_{i}{ext}"

CSV_PATH = "log_17.csv"

# ---- Fixed axes (keep constant across trials once chosen) ----
XMIN, XMAX = -250, 1000
YMIN, YMAX = -500, 1000

df = pd.read_csv(CSV_PATH)

# Keep only rows where plane coords exist
df = df.dropna(subset=["x_mm", "y_mm"]).copy()

if len(df) == 0:
    raise SystemExit("No x_mm/y_mm points in this CSV.")

x = df["x_mm"].to_numpy()
y = df["y_mm"].to_numpy()

plt.figure()
hb = plt.hexbin(
    x, y,
    gridsize=55,                      # increase for finer detail (e.g., 70)
    extent=[XMIN, XMAX, YMIN, YMAX],
    mincnt=1                          # hide empty bins
)
plt.colorbar(hb, label="count")
plt.xlim(XMIN, XMAX)
plt.ylim(YMIN, YMAX)
plt.xlabel("x_mm (plane)")
plt.ylabel("y_mm (plane)")
plt.title(f"Detections density (hexbin), N={len(df)}")
plt.tight_layout()

out = new_name()
plt.savefig(out, dpi=200)
print("Saved:", out)
plt.show()
