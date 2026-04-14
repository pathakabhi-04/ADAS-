import pandas as pd
import numpy as np

FPS = 30
ALPHA = 0.3

print("\nLoading phase2_tracks.csv...")
df = pd.read_csv("phase2_tracks.csv")

df = df[df["track_id"] >= 0]

# Filter vehicle classes
df = df[df["class"].isin([2,3,4,5])].copy()

if df.empty:
    print("No vehicle tracks found.")
    exit()

df = df.sort_values(["sequence", "track_id", "frame"])

df["dh"] = 0.0

for (seq, tid), group in df.groupby(["sequence", "track_id"]):
    group = group.sort_values("frame")
    h = group["h"].values
    dh = np.diff(h, prepend=h[0]) * FPS
    df.loc[group.index, "dh"] = dh

df["dh_smooth"] = df.groupby(["sequence", "track_id"])["dh"].transform(
    lambda x: x.ewm(alpha=ALPHA).mean()
)

def compute_ttc(row):
    if row["dh_smooth"] > 1e-4:
        return row["h"] / row["dh_smooth"]
    return np.inf

df["TTC"] = df.apply(compute_ttc, axis=1)

finite_ttc = df["TTC"].replace(np.inf, np.nan)

print("\n===== VEHICLE TTC OVERALL =====")
print("Min TTC:", finite_ttc.min())
print("Median TTC:", finite_ttc.median())
print("Mean TTC:", finite_ttc.mean())
print("Max TTC:", finite_ttc.max())

print("\n===== PER SEQUENCE =====")

for seq in df["sequence"].unique():
    seq_df = df[df["sequence"] == seq]
    seq_ttc = seq_df["TTC"].replace(np.inf, np.nan)
    print(f"\n{seq}")
    print("  Min TTC:", seq_ttc.min())
    print("  Median TTC:", seq_ttc.median())
    print("  Mean TTC:", seq_ttc.mean())