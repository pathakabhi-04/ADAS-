import os
import pandas as pd

base_path = "runs/detect/runs/detect/phase2_outputs"

all_rows = []

for sequence in os.listdir(base_path):
    sequence_path = os.path.join(base_path, sequence)
    label_dir = os.path.join(sequence_path, "labels")

    if not os.path.exists(label_dir):
        continue

    for file in sorted(os.listdir(label_dir)):
        if not file.endswith(".txt"):
            continue

        # Extract frame number from filename
        try:
            frame_id = int(file.split(".")[0].split("_")[-1])
        except:
            continue

        file_path = os.path.join(label_dir, file)

        with open(file_path, "r") as f:
            for line in f:
                parts = line.strip().split()

                # Skip empty lines
                if len(parts) < 6:
                    continue

                try:
                    cls = int(parts[0])
                    x = float(parts[1])
                    y = float(parts[2])
                    w = float(parts[3])
                    h = float(parts[4])
                    conf = float(parts[5])

                    # Track ID exists only if length == 7
                    if len(parts) >= 7:
                        track_id = int(parts[6])
                    else:
                        track_id = -1  # fallback (should rarely happen)

                    all_rows.append([
                        sequence,
                        frame_id,
                        track_id,
                        cls,
                        x,
                        y,
                        w,
                        h,
                        conf
                    ])

                except:
                    continue

df = pd.DataFrame(all_rows, columns=[
    "sequence",
    "frame",
    "track_id",
    "class",
    "x",
    "y",
    "w",
    "h",
    "confidence"
])

df.to_csv("phase2_tracks.csv", index=False)

print("Saved phase2_tracks.csv")
print("Total detections:", len(df))
print("Total unique tracks:", df['track_id'].nunique())