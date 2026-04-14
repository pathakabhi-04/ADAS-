from pathlib import Path

# Project root
ROOT = Path(__file__).resolve().parent

# Create configs folder if not exists
config_dir = ROOT / "configs"
config_dir.mkdir(exist_ok=True)

yaml_path = config_dir / "bdd100k.yaml"

yaml_content = """
path: dataset/bdd100k_yolo
train: images/train
val: images/val

names:
  0: person
  1: rider
  2: car
  3: bus
  4: truck
  5: motorcycle
  6: bicycle
"""

with open(yaml_path, "w") as f:
    f.write(yaml_content.strip())

print(f"YAML created at: {yaml_path}")