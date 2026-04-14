import os
from collections import defaultdict
import numpy as np

val_path = r"C:\Users\Dr-ShalluSharma\Desktop\BDDK_project\dataset\images\val" # <-- change this

groups = defaultdict(list)

for file in os.listdir(val_path):
    if file.endswith(".jpg"):
        video_id = file.split("-")[0]
        groups[video_id].append(file)

num_sequences = len(groups)

frame_counts = [len(groups[k]) for k in groups]

print("Total sequences:", num_sequences)
print("Total frames:", sum(frame_counts))
print("Average frames per sequence:", np.mean(frame_counts))
print("Median frames per sequence:", np.median(frame_counts))
print("Min frames in a sequence:", np.min(frame_counts))
print("Max frames in a sequence:", np.max(frame_counts))

# Check if frames within first few sequences are already sorted
for i, key in enumerate(list(groups.keys())[:3]):
    sorted_check = groups[key] == sorted(groups[key])
    print(f"Sequence {key} already sorted?:", sorted_check)