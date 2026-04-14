import cv2
import pandas as pd
import os
import datetime

VIDEO_NAME = "risk_v4_30fps_test.mp4"
VERSION = "v4"   # Must match risk file version

VIDEO_PATH = os.path.join("phase2_videos", VIDEO_NAME)

risk_file = f"phase3_pedestrian_risk_{VERSION}.csv"
print(f"Loading {risk_file}...")
df = pd.read_csv(risk_file)

sequence_name = VIDEO_NAME.replace(".mp4", "")
df = df[df["sequence"] == sequence_name]

if df.empty:
    print("No risk data found for this sequence.")
    exit()

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_NAME = f"risk_demo_{sequence_name}_{timestamp}.mp4"

frame_groups = dict(tuple(df.groupby("frame")))

cap = cv2.VideoCapture(VIDEO_PATH)

fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(OUTPUT_NAME, fourcc, fps, (width, height))

print("Processing video...")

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
            ttc = row["TTC"]
            track_id = row["track_id"]

            if risk == "HIGH":
                color = (0, 0, 255)
            elif risk == "MEDIUM":
                color = (0, 165, 255)
            else:
                color = (0, 255, 0)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            label = f"ID:{track_id} | {risk} | TTC:{ttc:.2f}s"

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