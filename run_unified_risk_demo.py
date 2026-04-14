import cv2
import pandas as pd
import os
from datetime import datetime

VIDEO_NAME = "miami_v2_30fps.mp4"   # change as needed
VERSION = "v1"

VIDEO_PATH = os.path.join("phase2_videos", VIDEO_NAME)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_NAME = f"unified_risk_demo_{VIDEO_NAME.replace('.mp4','')}_{timestamp}.mp4"

print("Loading unified risk CSV...")
df = pd.read_csv(f"phase3_unified_risk_{VERSION}.csv")

sequence_name = VIDEO_NAME.replace(".mp4", "")
df = df[df["sequence"] == sequence_name]

if df.empty:
    print("No unified risk data found for this sequence.")
    exit()

frame_groups = dict(tuple(df.groupby("frame")))

print("Opening video...")
cap = cv2.VideoCapture(VIDEO_PATH)

fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(OUTPUT_NAME, fourcc, fps, (width, height))

frame_idx = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if frame_idx in frame_groups:
        frame_data = frame_groups[frame_idx]

        for _, row in frame_data.iterrows():

            cx = row["x"] * width
            cy = row["y"] * height
            bw = row["w"] * width
            bh = row["h"] * height

            x1 = int(cx - bw / 2)
            y1 = int(cy - bh / 2)
            x2 = int(cx + bw / 2)
            y2 = int(cy + bh / 2)

            risk = row["risk"]
            obj_type = row["object_type"]
            ttc = row["TTC"]
            track_id = row["track_id"]

            # Color logic
            if risk == "HIGH":
                color = (0, 0, 255)
            elif risk == "MEDIUM":
                color = (0, 165, 255)
            else:
                if obj_type == "pedestrian":
                    color = (0, 255, 0)
                else:
                    color = (255, 255, 0)  # bluish for vehicle LOW

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            label = f"{obj_type[0].upper()}_ID:{track_id} | {risk} | TTC:{ttc:.2f}s"

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 0)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
                cv2.LINE_AA
            )

    out.write(frame)
    frame_idx += 1

cap.release()
out.release()

print(f"\nSaved annotated video: {OUTPUT_NAME}")