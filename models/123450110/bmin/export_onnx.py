from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[3]
FOLDER = Path(__file__).resolve().parent

CHECKPOINT = FOLDER / "best_model.pt"
OUTPUT = FOLDER / "cnn_b0.onnx"


def bangun_model():
    return nn.Sequential(
        nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
        ),
        nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
        ),
        nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
        ),
        nn.AdaptiveAvgPool2d((4, 1)),
        nn.Flatten(),
        nn.Dropout(0.3),
        nn.Linear(256, 4),
    )


def main():
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {CHECKPOINT}")

    model = bangun_model()

    state = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state)
    model.eval()

    contoh_input = torch.randn(1, 1, 64, 101)

    torch.onnx.export(
        model,
        contoh_input,
        OUTPUT,
        input_names=["fitur_log_mel"],
        output_names=["logits"],
        dynamic_axes={
            "fitur_log_mel": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
        opset_version=17,
    )

    print(f"ONNX berhasil diekspor: {OUTPUT}")
    print(f"Ukuran file: {OUTPUT.stat().st_size / 1024:.2f} KB")


if __name__ == "__main__":
    main()
