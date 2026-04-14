import pandas as pd

df = pd.read_csv("phase2_tracks.csv")

# Remove fallback track_id = -1 if any
df = df[df["track_id"] >= 0]

tpl = df.groupby(["sequence", "track_id"])["frame"].agg(["min", "max", "count"])
tpl["TPL"] = tpl["max"] - tpl["min"] + 1

print("\n===== OVERALL TPL STATS =====")
print("Mean TPL:", tpl["TPL"].mean())
print("Median TPL:", tpl["TPL"].median())
print("Tracks <3 frames:", (tpl["TPL"] < 3).sum())
print("Tracks >15 frames:", (tpl["TPL"] > 15).sum())

print("\n===== PER SEQUENCE =====")

for seq in df["sequence"].unique():
    seq_tpl = tpl.loc[seq]
    print(f"\n{seq}")
    print("  Mean TPL:", seq_tpl["TPL"].mean())
    print("  Median TPL:", seq_tpl["TPL"].median())
    print("  Tracks <3 frames:", (seq_tpl["TPL"] < 3).sum())
    print("  Tracks >15 frames:", (seq_tpl["TPL"] > 15).sum())