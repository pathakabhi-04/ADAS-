import pandas as pd
import numpy as np

VERSION = "v4"   # increment version

TTC_MAX = 10
HIGH_TTC = 1.5
MEDIUM_TTC = 4.0

HIGH_PERSIST = 8
MEDIUM_PERSIST = 5
DOWNGRADE_DELAY = 6

ttc_file = "phase3_ttc_v3_all.csv"  # TTC unchanged
print(f"\nLoading {ttc_file}...")
df = pd.read_csv(ttc_file)

df["TTC"] = df["TTC"].clip(upper=TTC_MAX)

df["raw_risk"] = "LOW"
df["risk"] = "LOW"


# ---------- RAW FRAME-LEVEL RISK ----------
def compute_raw_risk(row):

    # -----------------------------
    # 1️⃣ Frontal TTC-based risk
    # -----------------------------
    frontal_risk = "LOW"

    if row["y"] >= 0.5 and row["dh_smooth"] > 0.01:
        if row["TTC"] <= HIGH_TTC:
            frontal_risk = "HIGH"
        elif row["TTC"] <= MEDIUM_TTC:
            frontal_risk = "MEDIUM"

    # -----------------------------
    # 2️⃣ Lateral Crossing Risk (Smooth)
    # -----------------------------
    lateral_risk = "LOW"

    if (
        0.35 < row["x"] < 0.65
        and row["y"] > 0.55
        and abs(row["vx"]) > 0.02
        and row["h"] > 0.08
    ):

        center_offset = abs(row["x"] - 0.5)

        # MEDIUM band
        if center_offset < 0.15:
            lateral_risk = "MEDIUM"

        # HIGH when very central AND large
        if center_offset < 0.08 and row["h"] > 0.12:
            lateral_risk = "HIGH"

    # -----------------------------
    # Combine risks
    # -----------------------------
    priority = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}

    if priority[lateral_risk] > priority[frontal_risk]:
        return lateral_risk
    else:
        return frontal_risk


df["raw_risk"] = df.apply(compute_raw_risk, axis=1)


# ---------- TRACK-LEVEL PERSISTENCE ----------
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


print("\n===== FINAL RISK SUMMARY =====")

for seq in df["sequence"].unique():
    seq_df = df[df["sequence"] == seq]
    print(f"\n{seq}")
    print(seq_df["risk"].value_counts())


output_risk = f"phase3_pedestrian_risk_{VERSION}.csv"
df.to_csv(output_risk, index=False)

print(f"\nSaved {output_risk}")