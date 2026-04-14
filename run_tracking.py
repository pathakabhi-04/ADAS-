from ultralytics import YOLO
import os

# Load trained detector
model = YOLO("runs/train100k_from10k/weights/best.pt")

video_dir = "phase2_videos"

videos = [
    os.path.join(video_dir, f)
    for f in os.listdir(video_dir)
    if f.endswith(".mp4")
]

for video in videos:
    print(f"Tracking: {video}")
    
    model.track(
    source=video,
    tracker="bytetrack.yaml",
    persist=True,
    conf=0.20,
    iou=0.7,
    save=True,
    save_txt=True,        # 🔴 ADD THIS
    save_conf=True,       # 🔴 ADD THIS
    project="runs/detect",
    name="phase2_outputs/" + os.path.basename(video).split(".")[0],
    exist_ok=True
    
    )
print("Tracking complete.")