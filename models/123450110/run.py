
import subprocess
from pathlib import Path
import argparse
import time
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.protokol import data
from transformer import TransformerKlasifikasi


# IDENTITAS MODEL
NIM = Path(__file__).resolve().parent.name
JALUR = "trf"


# KONFIGURASI TRAINING
EPOCHS = 2
BATCH_SIZE = 32
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.01
N_KELAS = 4
N_FOLD = 3


# UTILITAS
def atur_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ke_tensor(X, y=None):
    X_tensor = torch.as_tensor(X, dtype=torch.float32)

    if y is None:
        return X_tensor

    y_tensor = torch.as_tensor(y, dtype=torch.long)
    return X_tensor, y_tensor


def hitung_bobot_kelas(y):
    jumlah_kelas = np.bincount(y, minlength=N_KELAS)

    if np.any(jumlah_kelas == 0):
        raise ValueError(
            "Ada kelas yang tidak ditemukan pada data training."
        )

    bobot = len(y) / (N_KELAS * jumlah_kelas)
    return torch.tensor(bobot, dtype=torch.float32)


# TRAINING DAN PREDIKSI
def latih_dan_prediksi(
    seed,
    fold=0,
    final=False,
    perangkat="cpu",
    gunakan_positional=True,
    gunakan_class_weighting=False,
):
    atur_seed(seed)

    device = torch.device(perangkat)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA tidak tersedia pada perangkat ini.")

    print("\nMemuat dataset asli...")

    Xtr, ytr, Xva, yva, Xte, yte = data.muat(lipatan=fold)

    print(f"Fold     : {fold}")
    print(f"Training : {Xtr.shape} | {ytr.shape}")
    print(f"Validasi : {Xva.shape} | {yva.shape}")
    print(f"Pengujian: {Xte.shape} | {yte.shape}")

    if len(Xtr) == 0 or len(Xva) == 0:
        raise ValueError("Data training atau validasi kosong.")

    if Xtr.ndim != 3 or Xtr.shape[1:] != (64, 101):
        raise ValueError(
            f"Bentuk fitur tidak sesuai. Diharapkan (N,64,101), "
            f"didapatkan {Xtr.shape}"
        )

    X_train, y_train = ke_tensor(Xtr, ytr)
    X_validasi = ke_tensor(Xva)

    dataset = TensorDataset(X_train, y_train)

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )

    model = TransformerKlasifikasi(
        gunakan_positional=gunakan_positional
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    bobot_kelas = None

    if gunakan_class_weighting:
        bobot_kelas = hitung_bobot_kelas(ytr).to(device)
        print(f"Bobot kelas: {bobot_kelas.cpu().numpy()}")

    print(f"Positional embedding: {gunakan_positional}")
    print(f"Class weighting: {gunakan_class_weighting}")
    print(f"\nMemulai training Transformer pada {device}...")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0

        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()

            logits = model(xb)

            if logits.ndim != 2 or logits.shape[1] != N_KELAS:
                raise ValueError(
                    f"Output model harus [batch,4], "
                    f"didapatkan {logits.shape}"
                )

            loss = torch.nn.functional.cross_entropy(
                logits,
                yb,
                weight=bobot_kelas,
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(xb)

        rata_loss = total_loss / len(dataset)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"- Loss: {rata_loss:.4f}"
        )

    # PREDIKSI VALIDASI
    model.eval()
    X_validasi = X_validasi.to(device)

    with torch.no_grad():
        pred_val = (
            model(X_validasi)
            .argmax(dim=1)
            .cpu()
            .numpy()
        )

    # PREDIKSI TEST HANYA PADA TAHAP FINAL
    pred_test = None

    if final:
        if Xte is None or len(Xte) == 0:
            raise ValueError("Data pengujian kosong.")

        X_test = ke_tensor(Xte).to(device)

        with torch.no_grad():
            pred_test = (
                model(X_test)
                .argmax(dim=1)
                .cpu()
                .numpy()
            )

    return pred_val, pred_test, model


# MAIN
def main():
    parser = argparse.ArgumentParser(
        description="Training Transformer - Capstone Tim 6"
    )

    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--fold",
        type=int,
        choices=[0, 1, 2],
        default=0,
    )
    parser.add_argument("--final", action="store_true")
    parser.add_argument(
        "--perangkat",
        choices=["cpu", "cuda"],
        default="cpu",
    )
    parser.add_argument(
        "--tanpa-positional",
        action="store_true",
        help="Menonaktifkan positional embedding untuk ablation.",
    )
    parser.add_argument(
        "--class-weighting",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pembobotan kelas; konfigurasi akhir Sprint 2 memakai ON. "
             "Matikan untuk ablation dengan --no-class-weighting.",
    )
    parser.add_argument(
        "--tag",
        default="final_transformer",
        help="Nama pembeda eksperimen.",
    )
    parser.add_argument(
        "--out-metrics",
        type=Path,
        default=None,
        help="Lokasi khusus penyimpanan metrics.json.",
    )

    args = parser.parse_args()

    gunakan_positional = not args.tanpa_positional

    print("=" * 55)
    print("CAPSTONE TIM 6 - TRANSFORMER")
    print("=" * 55)

    print(f"NIM                 : {NIM}")
    print(f"Seed                : {args.seed}")
    print(f"Fold                : {args.fold}")
    print(f"Final               : {args.final}")
    print(f"Perangkat           : {args.perangkat}")
    print(f"Positional embedding: {gunakan_positional}")
    print(f"Class weighting     : {args.class_weighting}")
    print(f"Tag eksperimen      : {args.tag}")

    folder_hasil = (
        Path("results")
        / NIM
        / args.tag
        / f"seed_{args.seed}_fold_{args.fold}"
    )
    folder_hasil.mkdir(parents=True, exist_ok=True)

    waktu_mulai = time.time()

    pred_val, pred_test, model = latih_dan_prediksi(
        seed=args.seed,
        fold=args.fold,
        final=args.final,
        perangkat=args.perangkat,
        gunakan_positional=gunakan_positional,
        gunakan_class_weighting=args.class_weighting,
    )

    path_val = folder_hasil / "pred_val.npy"
    np.save(path_val, pred_val)
    print(f"\nPrediksi validasi disimpan: {path_val} {pred_val.shape}")

    if args.out_metrics is None:
        np.save(Path("results") / NIM / "pred_val.npy", pred_val)

    if pred_test is not None:
        path_test = folder_hasil / "pred_test.npy"
        np.save(path_test, pred_test)
        print(f"Prediksi pengujian disimpan: {path_test} {pred_test.shape}")

    path_model = folder_hasil / "model_transformer.pt"
    torch.save(model.state_dict(), path_model)
    print(f"Model disimpan: {path_model}")

    durasi = time.time() - waktu_mulai

    perintah_evaluasi = [
        sys.executable,
        "-m",
        "src.common.evaluate",
        "--nim", NIM,
        "--model", JALUR,
        "--seed", str(args.seed),
        "--pred-val", str(path_val),
        "--durasi", str(durasi),
        "--perangkat",
        "cpu laptop" if args.perangkat == "cpu" else "cuda",
    ]

    if args.final and pred_test is not None:
        perintah_evaluasi.extend(["--pred-test", str(path_test)])

    if args.out_metrics is not None:
        args.out_metrics.parent.mkdir(parents=True, exist_ok=True)
        perintah_evaluasi.extend(["--out", str(args.out_metrics)])

    print("\nMenjalankan evaluator resmi...", flush=True)
    subprocess.run(perintah_evaluasi, check=True)

    print("Evaluasi Transformer selesai.")
    print(f"\nDurasi: {durasi:.2f} detik")
    print("\nTraining dan evaluasi resmi Transformer selesai.")


if __name__ == "__main__":
    main()
