from ultralytics import YOLO
from pathlib import Path

def main():
    ROOT = Path(__file__).resolve().parent

    MODEL_PATH = ROOT / "pretrained" / "best_10k.pt"
    DATA_YAML = ROOT / "configs" / "bdd100k.yaml"

    RUNS_DIR = ROOT / "runs"
    RUN_NAME = "train100k_from10k"

    last_checkpoint = RUNS_DIR / RUN_NAME / "weights" / "last.pt"

    if last_checkpoint.exists():
        print("Resuming from last checkpoint...")
        model = YOLO(str(last_checkpoint))
        model.train(resume=True)

    else:
        print("Starting fresh 100K training...")
        model = YOLO(str(MODEL_PATH))

        model.train(
            data=str(DATA_YAML),
            epochs=100,
            imgsz=640,
            batch=64,
            workers=8,
            device=0,
            project=str(RUNS_DIR),
            name=RUN_NAME,
            exist_ok=True,
            save=True,
            save_period=1,
            patience=20
        )

if __name__ == "__main__":
    main()