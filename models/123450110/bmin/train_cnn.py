"""Pelatihan ulang CNN B0 untuk integrasi Backlog #26.

Hanya menggunakan prediksi validasi untuk memilih checkpoint.
Tidak menjalankan evaluasi data test.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.protokol import data


SEED = 1
EPOCHS = 12
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.3
N_KELAS = 4

OUT = Path(__file__).resolve().parent
ARSIP_B0 = ROOT / "results" / "122450048" / "ablation" / "B0_pred_val.npy"


def bangun_model():
    def blok(masuk, keluar):
        return nn.Sequential(
            nn.Conv2d(masuk, keluar, kernel_size=3, padding=1),
            nn.BatchNorm2d(keluar),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

    return nn.Sequential(
        blok(1, 16),
        blok(16, 32),
        blok(32, 64),
        nn.AdaptiveAvgPool2d((4, 1)),
        nn.Flatten(),
        nn.Dropout(DROPOUT),
        nn.Linear(64 * 4, N_KELAS),
    )


def prediksi(model, X):
    model.eval()
    with torch.no_grad():
        return model(X).argmax(dim=1).cpu().numpy()


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(1)

    print("Memuat data train dan validasi...")
    Xtr, ytr, Xva, yva, _, _ = data.muat()

    Xtr = torch.from_numpy(np.asarray(Xtr, dtype=np.float32))[:, None]
    ytr = torch.from_numpy(np.asarray(ytr, dtype=np.int64))
    Xva = torch.from_numpy(np.asarray(Xva, dtype=np.float32))[:, None]
    yva = np.asarray(yva, dtype=np.int64)

    if Xtr.shape[1:] != (1, 64, 101):
        raise ValueError(f"Bentuk data train tidak sesuai: {tuple(Xtr.shape)}")

    if Xva.shape[1:] != (1, 64, 101):
        raise ValueError(f"Bentuk data validasi tidak sesuai: {tuple(Xva.shape)}")

    print(f"Train: {tuple(Xtr.shape)}")
    print(f"Validasi: {tuple(Xva.shape)}")

    model = bangun_model()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    best_acc = -1.0
    best_epoch = 0
    best_state = None

    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(Xtr))
        total_loss = 0.0

        for i in range(0, len(Xtr), BATCH_SIZE):
            idx = order[i:i + BATCH_SIZE]

            optimizer.zero_grad()
            logits = model(Xtr[idx])
            loss = F.cross_entropy(logits, ytr[idx])
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(idx)

        pred_val = prediksi(model, Xva)
        val_acc = float((pred_val == yva).mean())

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"loss={total_loss / len(Xtr):.4f} | "
            f"val_acc={val_acc:.6f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())

    if best_state is None:
        raise RuntimeError("Checkpoint terbaik tidak berhasil diperoleh.")

    model.load_state_dict(best_state)
    final_pred = prediksi(model, Xva)

    checkpoint_path = OUT / "best_model.pt"
    torch.save(best_state, checkpoint_path)

    hasil = {
        "model": "CNN B0",
        "seed": SEED,
        "epoch_terpilih": best_epoch,
        "val_accuracy": best_acc,
        "val_macro_f1": float(
            __import__("sklearn.metrics", fromlist=["f1_score"])
            .f1_score(yva, final_pred, average="macro")
        ),
        "val_mae": float(np.abs(yva - final_pred).mean()),
        "n_val": int(len(yva)),
        "n_test": 0,
        "checkpoint": "best_model.pt",
        "konfigurasi": {
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "dropout": DROPOUT,
            "batch_norm": True,
            "input_shape": [1, 64, 101],
        },
    }

    (OUT / "training_metrics.json").write_text(
        json.dumps(hasil, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nCheckpoint tersimpan:", checkpoint_path)
    print(json.dumps(hasil, indent=2))

    if ARSIP_B0.exists():
        pred_asli = np.load(ARSIP_B0)
        sama = bool(np.array_equal(final_pred, pred_asli))
        print(f"\nPrediksi sama dengan B0 Boby: {sama}")
        print(
            "Jumlah prediksi berbeda:",
            int(np.sum(final_pred != pred_asli))
            if len(final_pred) == len(pred_asli)
            else "ukuran prediksi berbeda",
        )


if __name__ == "__main__":
    main()
