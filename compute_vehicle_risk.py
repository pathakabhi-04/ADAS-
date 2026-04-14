import pandas as pd
import numpy as np

VERSION = "v1"

HIGH_TTC = 2.5
MEDIUM_TTC = 6.0

HIGH_PERSIST = 6
MEDIUM_PERSIST = 4
DOWNGRADE_DELAY = 6

print("\nLoading phase3_ttc_v2.csv...")
df = pd.read_csv("phase3_ttc_v3_all.csv")

# Filter vehicle classes
df = df[df["class"].isin([2,3,4,5])].copy()

if df.empty:
    print("No vehicle tracks found.")
    exit()

df["raw_risk"] = "LOW"
df["risk"] = "LOW"

def compute_raw_vehicle_risk(row):

    center_offset = abs(row["x"] - 0.5)

    longitudinal_risk = "LOW"

    # ---------- Longitudinal logic ----------
    if center_offset < 0.25 and row["h"] > 0.08:

        if (
            center_offset < 0.15 and
            row["h"] > 0.12 and
            row["TTC"] <= HIGH_TTC and
            row["dh_smooth"] > 0
        ):
            longitudinal_risk = "HIGH"

        elif row["TTC"] <= MEDIUM_TTC:
            longitudinal_risk = "MEDIUM"

    # ---------- Lateral crossing (secondary) ----------
    lateral_risk = "LOW"

    if (
        abs(row["vx"]) > 0.03 and
        0.35 < row["x"] < 0.65 and
        row["h"] > 0.10
    ):
        if row["TTC"] <= HIGH_TTC:
            lateral_risk = "HIGH"
        else:
            lateral_risk = "MEDIUM"

    # ---------- Combine ----------
    priority = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}

    if priority[lateral_risk] > priority[longitudinal_risk]:
        return lateral_risk
    else:
        return longitudinal_risk


df["raw_risk"] = df.apply(compute_raw_vehicle_risk, axis=1)

print("Applying persistence logic...")

for (seq, tid), group in df.groupby(["sequence", "track_id"]):
    group = group.sort_values("frame")

    high_count = 0
    med_count = 0
    downgrade_count = 0
    current_state = "LOW"

    for idx in group.index:
        raw = df.loc[idx, "raw_risk"]

        if raw == "HIGH":
            high_count += 1
            med_count = 0
            downgrade_count = 0
        elif raw == "MEDIUM":
            med_count += 1
            high_count = 0
            downgrade_count = 0
        else:
            downgrade_count += 1
            high_count = 0
            med_count = 0

        if high_count >= HIGH_PERSIST:
            current_state = "HIGH"
        elif med_count >= MEDIUM_PERSIST and current_state != "HIGH":
            current_state = "MEDIUM"

        if downgrade_count >= DOWNGRADE_DELAY:
            current_state = "LOW"

        df.loc[idx, "risk"] = current_state

print("\n===== VEHICLE RISK SUMMARY =====")

for seq in df["sequence"].unique():
    seq_df = df[df["sequence"] == seq]
    print(f"\n{seq}")
    print(seq_df["risk"].value_counts())

output_file = f"phase3_vehicle_risk_{VERSION}.csv"
df.to_csv(output_file, index=False)

print(f"\nSaved {output_file}")