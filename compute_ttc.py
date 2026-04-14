import pandas as pd
import numpy as np

FPS = 30
ALPHA = 0.3  # EMA smoothing factor
VERSION = "v3_all"   # Updated version name (universal)

print("\nLoading phase2_tracks.csv...")
df = pd.read_csv("phase2_tracks.csv")

# Remove invalid tracks
df = df[df["track_id"] >= 0].copy()

if df.empty:
    print("No tracks found.")
    exit()

# Sort properly
df = df.sort_values(["sequence", "track_id", "frame"])

# Initialize motion columns
df["vx"] = 0.0
df["vy"] = 0.0
df["dh"] = 0.0

print("Computing motion features for ALL classes...")

for (seq, tid), group in df.groupby(["sequence", "track_id"]):
    group = group.sort_values("frame")

    cx = group["x"].values
    cy = group["y"].values
    h = group["h"].values

    vx = np.diff(cx, prepend=cx[0]) * FPS
    vy = np.diff(cy, prepend=cy[0]) * FPS
    dh = np.diff(h, prepend=h[0]) * FPS

    df.loc[group.index, "vx"] = vx
    df.loc[group.index, "vy"] = vy
    df.loc[group.index, "dh"] = dh

# EMA smoothing on dh
df["dh_smooth"] = df.groupby(["sequence", "track_id"])["dh"].transform(
    lambda x: x.ewm(alpha=ALPHA).mean()
)

# TTC computation
def compute_ttc(row):
    if row["dh_smooth"] > 1e-4:
        return row["h"] / row["dh_smooth"]
    return np.inf

df["TTC"] = df.apply(compute_ttc, axis=1)

finite_ttc = df["TTC"].replace(np.inf, np.nan)

print("\n===== OVERALL TTC STATS (ALL CLASSES) =====")
print("Min TTC:", finite_ttc.min())
print("Median TTC:", finite_ttc.median())
print("Mean TTC:", finite_ttc.mean())
print("Max TTC (finite):", finite_ttc.max())

print("\nDH SMOOTH STATS")
print("Min dh_smooth:", df["dh_smooth"].min())
print("Max dh_smooth:", df["dh_smooth"].max())
print("Mean dh_smooth:", df["dh_smooth"].mean())

print("\n===== PER SEQUENCE TTC =====")

for seq in df["sequence"].unique():
    seq_df = df[df["sequence"] == seq]
    seq_ttc = seq_df["TTC"].replace(np.inf, np.nan)

    print(f"\n{seq}")
    print("  Min TTC:", seq_ttc.min())
    print("  Median TTC:", seq_ttc.median())
    print("  Mean TTC:", seq_ttc.mean())
    print("  Max TTC:", seq_ttc.max())

# Save universal TTC file
output_ttc = f"phase3_ttc_{VERSION}.csv"
df.to_csv(output_ttc, index=False)

print(f"\nSaved {output_ttc}")