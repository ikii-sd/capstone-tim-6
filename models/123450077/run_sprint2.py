"""Eksperimen Autoencoder Sprint 2 - Tim 6."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.protokol import data
from src.common import manifest, split
from run import buat_model, ke_tensor, ke_label

NIM = "123450077"

EPOCH_PRETRAIN = 10
EPOCH_CLASSIFIER = 40
BATCH_SIZE = 128
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001

OUTPUT = AKAR / "results" / NIM / "sprint2"


def muat_non_test():
    """Memuat kondisi train dan validation saja."""

    if os.environ.get("DATA_SINTETIS") == "1":
        raise ValueError("Data sintetis tidak diizinkan.")

    folder = data._folder_sesi()

    baris = data._baca_csv(
        folder / "label.csv",
        data.KOLOM_LABEL
    )

    baris.sort(
        key=lambda b: float(b["t_mulai_host"])
    )

    id_train, id_val, id_test = data.bagi_ulangan(
        [int(b["ulangan"]) for b in baris]
    )

    data.periksa_kebocoran(
        np.asarray(id_train),
        np.asarray(id_val),
        np.asarray(id_test)
    )

    audio = data._Audio(folder)

    Xtr, ytr = [], []
    Xva, yva = [], []

    for b in baris:
        ulangan = int(b["ulangan"])

        # Lewati kondisi test sebelum membaca potongan audio.
        if ulangan in id_test:
            continue

        rekaman = audio.potongan(
            float(b["t_mulai_host"]),
            data.DURASI_S * data.SR
        )

        jendela = data.potong(rekaman)
        fitur = data.log_mel(jendela)

        label = data.label_dari_faktor(
            int(b["kipas"]),
            int(b["pompa"]),
            int(b["buzzer"]),
            int(b["lampu"])
        )

        if ulangan in id_train:
            Xtr.append(fitur)
            ytr.extend([label] * len(fitur))

        elif ulangan in id_val:
            Xva.append(fitur)
            yva.extend([label] * len(fitur))

        else:
            raise ValueError("Ulangan tidak dikenal.")

    Xtr = np.concatenate(Xtr)
    Xva = np.concatenate(Xva)

    ytr = np.asarray(ytr, dtype=np.int64)
    yva = np.asarray(yva, dtype=np.int64)

    # Normalisasi hanya dari data training.
    mean = Xtr.mean(axis=(0, 2), keepdims=True)
    std = Xtr.std(axis=(0, 2), keepdims=True) + 1e-6

    Xtr = ((Xtr - mean) / std).astype(np.float32)
    Xva = ((Xva - mean) / std).astype(np.float32)

    assert Xtr.shape == (3024, 64, 101)
    assert Xva.shape == (432, 64, 101)

    assert len(Xtr) == len(ytr)
    assert len(Xva) == len(yva)

    assert np.isfinite(Xtr).all()
    assert np.isfinite(Xva).all()

    print("Train:", sorted(id_train))
    print("Validation:", sorted(id_val))
    print("Test dikecualikan:", sorted(id_test))

    return Xtr, ytr, Xva, yva


def periksa_hash():
    aktual = manifest.data_hash(
        f"split:{split.SEED_SPLIT}".encode()
    )

    expected = manifest.baca()["data_hash"]

    if aktual != expected:
        raise ValueError("Data hash tidak sesuai MANIFEST.")

    print("DATA_HASH:", aktual)

    return aktual


def eksperimen(Xtr, ytr, Xva, yva, seed, encoder, weight):
    import torch
    import torch.nn as nn
    import time

    torch.manual_seed(seed)
    np.random.seed(seed)

    mulai = time.perf_counter()

    X = ke_tensor(Xtr)
    y = ke_label(ytr)
    X_val = ke_tensor(Xva)

    model = buat_model()

    # Tahap 1: pretraining autoencoder.
    optimizer_ae = torch.optim.Adam(
        list(model.encoder.parameters())
        + list(model.decoder.parameters()),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    loss_ae = nn.MSELoss()

    print("\n=== PRETRAINING AUTOENCODER ===")

    for epoch in range(EPOCH_PRETRAIN):
        model.train()
        indeks = torch.randperm(len(X))
        losses = []

        for idx in indeks.split(BATCH_SIZE):
            xb = X[idx]

            optimizer_ae.zero_grad()

            rekonstruksi, _ = model(xb)

            loss = loss_ae(rekonstruksi, xb)
            loss.backward()
            optimizer_ae.step()

            losses.append(loss.item())

        print(
            f"Pretrain {epoch + 1}/{EPOCH_PRETRAIN}"
            f" - Loss: {np.mean(losses):.6f}",
            flush=True
        )

    # Tahap 2: konfigurasi encoder.
    for p in model.decoder.parameters():
        p.requires_grad = False

    for p in model.encoder.parameters():
        p.requires_grad = encoder == "E1"

    # Bobot kelas hanya dihitung dari training.
    if weight == "W1":
        counts = np.bincount(ytr, minlength=4)

        assert np.all(counts > 0)

        class_weights = len(ytr) / (4 * counts)

        bobot = torch.tensor(
            class_weights,
            dtype=torch.float32
        )

        print("Class weights:", class_weights)

    else:
        bobot = None

    loss_cls = nn.CrossEntropyLoss(weight=bobot)

    optimizer_cls = torch.optim.Adam(
        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # Tahap 3: training classifier.
    print("\n=== TRAINING CLASSIFIER ===")

    for epoch in range(EPOCH_CLASSIFIER):
        model.train()

        if encoder == "E0":
            model.encoder.eval()

        indeks = torch.randperm(len(X))
        losses = []

        for idx in indeks.split(BATCH_SIZE):
            xb = X[idx]
            yb = y[idx]

            optimizer_cls.zero_grad()

            encoded = model.encoder(xb)
            logits = model.classifier(encoded)

            loss = loss_cls(logits, yb)

            loss.backward()
            optimizer_cls.step()

            losses.append(loss.item())

        print(
            f"Classifier {epoch + 1}/{EPOCH_CLASSIFIER}"
            f" - Loss: {np.mean(losses):.6f}",
            flush=True
        )

    # Tahap 4: prediksi validation saja.
    model.eval()

    predictions = []

    with torch.no_grad():
        for xb in X_val.split(BATCH_SIZE):
            encoded = model.encoder(xb)
            logits = model.classifier(encoded)

            predictions.append(
                logits.argmax(dim=1).cpu().numpy()
            )

    pred = np.concatenate(predictions)

    durasi = time.perf_counter() - mulai

    return pred, durasi


def simpan_hasil(
    pred, yva, seed, encoder, weight,
    durasi, data_hash
):
    import json
    from src.common import evaluate

    folder = (
        OUTPUT
        / (
    f"{encoder}-{weight}"
    if EPOCH_CLASSIFIER == 20
    else f"{encoder}-{weight}-ep{EPOCH_CLASSIFIER}"
)
        / f"seed_{seed}"
    )

    folder.mkdir(parents=True, exist_ok=True)

    assert pred.shape == yva.shape
    assert np.isin(pred, range(4)).all()

    np.save(folder / "pred_val.npy", pred)

    metrik = evaluate.metrik_klasifikasi(
        yva, pred
    )

    hasil = {
        "metrik": {
            "val_acc": round(metrik["acc"], 6),
            "val_macro_f1": round(
                metrik["macro_f1"], 6
            ),
            "val_mae": round(
                float(np.abs(yva - pred).mean()), 6
            )
        },
        "seed": seed,
        "data_hash": data_hash,
        "perangkat": "cpu laptop",
        "model": "ae",
        "n_val": len(yva),
        "n_test": 0,
        "durasi_detik": round(durasi, 2)
    }

    konfigurasi = {
        "encoder": encoder,
        "class_weight": weight,
        "seed": seed,
        "epoch_pretrain": EPOCH_PRETRAIN,
        "epoch_classifier": EPOCH_CLASSIFIER,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "window_seconds": data.JENDELA_S,
        "stride_seconds": data.GESER_S,
        "split_seed": split.SEED_SPLIT
    }

    for nama, isi in [
        ("metrics.json", hasil),
        ("config.json", konfigurasi)
    ]:
        (folder / nama).write_text(
            json.dumps(isi, indent=2) + "\n",
            encoding="utf-8"
        )

    print("\n=== HASIL EKSPERIMEN ===")
    print(json.dumps(hasil, indent=2))
    print("Disimpan di:", folder)


def main():
    global EPOCH_CLASSIFIER
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        choices=[1, 2, 3],
        default=1
    )

    parser.add_argument(
        "--encoder",
        choices=["E0", "E1"],
        default="E0"
    )

    parser.add_argument(
        "--weight",
        choices=["W0", "W1"],
        default="W0"
    )

    parser.add_argument(
        "--check-data",
        action="store_true"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        choices=[20, 40],
        default=40
    )

    args = parser.parse_args()
    EPOCH_CLASSIFIER = args.epochs

    data_hash = periksa_hash()

    Xtr, ytr, Xva, yva = muat_non_test()

    print("Shape train:", Xtr.shape)
    print("Shape validation:", Xva.shape)

    if args.check_data:
        print("PASS: Pemeriksaan data Sprint 2")
        return

    print(
        f"Konfigurasi: {args.encoder}-{args.weight}"
        f" | Seed: {args.seed}"
    )

    pred, durasi = eksperimen(
        Xtr, ytr, Xva, yva,
        args.seed,
        args.encoder,
        args.weight
    )

    simpan_hasil(
        pred, yva,
        args.seed,
        args.encoder,
        args.weight,
        durasi,
        data_hash
    )


if __name__ == "__main__":
    main()
