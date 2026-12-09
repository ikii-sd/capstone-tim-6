"""CNN 2D (jalur cnn): taksiran jumlah alat bersuara (0..3) dari log-mel 64 x 101.

    python models/122450048/run.py --seed 1 [--final]

Hiperparameter bisa diubah lewat opsi (untuk tuning dan ablation), misalnya:
    python models/122450048/run.py --seed 1 --dropout 0 --wd 0

Ablation Sprint 2 (satu seed per varian, lihat catatan.md):
    python models/122450048/run.py --seed 1 --tag W1 --bobot-kelas
    python models/122450048/run.py --seed 1 --tag P1 --pita-hz 1300

Dengan --tag, salinan metrik varian disimpan di results/<nim>/ablation/<tag>.json
sehingga metrics.json utama tetap milik konfigurasi akhir.
"""
# Model milik 122450048 (David Boby C. Nainggolan)
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402  (protokol tim yang dibekukan)

NIM = Path(__file__).resolve().parent.name     # nama folder = NIM
JALUR = "cnn"                                   # cnn | tl | rnn | trf | ae
N_KELAS = 4                                     # jumlah alat bersuara: 0, 1, 2, 3


def pusat_pita() -> np.ndarray:
    """Frekuensi pusat tiap pita mel (Hz), diambil dari filter bank protokol itu sendiri."""
    bank = data._bank_mel()
    freq = np.linspace(0.0, data.SR / 2, data.N_FFT // 2 + 1)
    return freq[bank.argmax(axis=1)]


def jumlah_pita(hz_maks: float) -> int:
    """Banyak pita mel terendah yang pusatnya <= hz_maks."""
    n = int((pusat_pita() <= hz_maks).sum())
    if n < 4:
        raise ValueError(f"--pita-hz {hz_maks} hanya menyisakan {n} pita; model butuh minimal 4")
    return n


def bobot_seimbang(torch, y) -> "object":
    """Bobot kebalikan frekuensi (seperti class_weight='balanced')."""
    n = np.bincount(np.asarray(y), minlength=N_KELAS).astype(np.float64)
    w = len(y) / (N_KELAS * np.maximum(n, 1.0))
    return torch.tensor(w, dtype=torch.float32)


def bangun_model(torch, dropout: float, pakai_bn: bool):
    """Masukan (B, 1, n_pita, 101) -> logit (B, 4)."""
    nn = torch.nn

    def blok(masuk: int, keluar: int):
        lapis = [nn.Conv2d(masuk, keluar, kernel_size=3, padding=1)]
        if pakai_bn:
            lapis.append(nn.BatchNorm2d(keluar))
        lapis += [nn.ReLU(), nn.MaxPool2d(2)]
        return nn.Sequential(*lapis)

    return nn.Sequential(
        blok(1, 16), blok(16, 32), blok(32, 64),   # (64, 101) -> (8, 12)
        nn.AdaptiveAvgPool2d((4, 1)),               # rata-rata waktu, pertahankan 4 zona frekuensi
        nn.Flatten(),                               # 64 * 4 = 256
        nn.Dropout(dropout),                        # regularisasi
        nn.Linear(64 * 4, N_KELAS),
    )


def prediksi(torch, model, X, batch: int = 256) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(X[i:i + batch]).argmax(1).numpy() for i in range(0, len(X), batch)])


def latih_dan_prediksi(seed: int, final: bool, hp: argparse.Namespace):
    """Kembalikan (pred_val, pred_test|None, ringkas)."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)
    Xtr, ytr, Xva, yva, Xte, _ = data.muat()

    n_pita = jumlah_pita(hp.pita_hz)
    pusat = pusat_pita()
    if n_pita < data.N_MEL:
        print(f"ablation pita: {n_pita}/{data.N_MEL} pita terendah dipakai "
              f"(pusat tertinggi {pusat[n_pita - 1]:.0f} Hz)", flush=True)

    def ke_tensor(X):
        X = np.asarray(X, dtype=np.float32)[:, :n_pita, :]
        return torch.from_numpy(X)[:, None]            # (N, 1, n_pita, 101)

    X, y = ke_tensor(Xtr), torch.from_numpy(np.asarray(ytr, dtype=np.int64))
    Xv, yv = ke_tensor(Xva), np.asarray(yva)
    print(f"X latih {tuple(X.shape)}, X val {tuple(Xv.shape)}, kelas {np.bincount(ytr, minlength=N_KELAS).tolist()}",
          flush=True)

    bobot = bobot_seimbang(torch, ytr) if hp.bobot_kelas else None
    if bobot is not None:
        print("ablation bobot kelas: " + ", ".join(f"{i}:{w:.3f}" for i, w in enumerate(bobot.tolist())), flush=True)

    model = bangun_model(torch, hp.dropout, not hp.tanpa_bn)
    opt = torch.optim.AdamW(model.parameters(), lr=hp.lr, weight_decay=hp.wd)

    terbaik, state = -1.0, None
    for epoch in range(hp.epoch):
        model.train()
        urut = torch.randperm(len(X))
        total = 0.0
        for i in range(0, len(X), hp.batch):
            idx = urut[i:i + hp.batch]
            opt.zero_grad()
            loss = F.cross_entropy(model(X[idx]), y[idx], weight=bobot)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        acc = float((prediksi(torch, model, Xv) == yv).mean())
        print(f"epoch {epoch + 1}/{hp.epoch}  loss {total / len(X):.4f}  val_acc {acc:.4f}", flush=True)
        if acc > terbaik:
            terbaik, state = acc, copy.deepcopy(model.state_dict())

    model.load_state_dict(state)               # pakai epoch dengan val_acc terbaik
    pred_val = prediksi(torch, model, Xv)
    pred_test = prediksi(torch, model, ke_tensor(Xte)) if final and Xte is not None else None

    # MAE jumlah alat: metrik utama kasus ini, tidak dihitung src/common/evaluate.py
    mae = float(np.abs(yv - pred_val).mean())
    salah = {}
    for b, p in zip(yv, pred_val):
        if b != p:
            salah[f"{int(b)}->{int(p)}"] = salah.get(f"{int(b)}->{int(p)}", 0) + 1
    print(f"val_mae {mae:.6f} | jendela salah {int((yv != pred_val).sum())}/{len(yv)} | pola {salah}", flush=True)

    ringkas = {"val_mae": mae, "n_pita": n_pita,
               "pita_hz_maks": float(pusat[n_pita - 1]),
               "bobot_kelas": bool(hp.bobot_kelas),
               "jendela_salah": int((yv != pred_val).sum()),
               "pola_kesalahan": salah}
    return pred_val, pred_test, ringkas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--epoch", type=int, default=12)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4, help="weight decay AdamW")
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--tanpa-bn", action="store_true", help="ablation: tanpa BatchNorm")
    ap.add_argument("--bobot-kelas", action="store_true",
                    help="ablation W1: bobot kebalikan frekuensi pada cross-entropy")
    ap.add_argument("--pita-hz", type=float, default=data.FMAX,
                    help="ablation P1: pakai pita mel yang pusatnya <= nilai ini (Hz); bawaan 8000 = semua pita")
    ap.add_argument("--tag", default=None,
                    help="nama varian ablation; salinan metrik disimpan di results/<nim>/ablation/<tag>.json")
    a = ap.parse_args()
    t0 = time.time()
    pred_val, pred_test, ringkas = latih_dan_prediksi(a.seed, a.final, a)
    durasi = time.time() - t0
    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", np.asarray(pred_val))
    perintah = [sys.executable, "-m", "src.common.evaluate", "--nim", NIM, "--model", JALUR, "--seed", str(a.seed),
                "--pred-val", str(out / "pred_val.npy"), "--durasi", f"{durasi:.1f}", "--perangkat", a.perangkat]
    if pred_test is not None:
        np.save(out / "pred_test.npy", np.asarray(pred_test))
        perintah += ["--pred-test", str(out / "pred_test.npy")]
    subprocess.run(perintah, check=True, cwd=AKAR)

    if a.tag:
        hasil = json.loads((out / "metrics.json").read_text("utf-8"))
        hasil["tag"] = a.tag
        hasil["varian"] = {"bobot_kelas": ringkas["bobot_kelas"], "n_pita": ringkas["n_pita"],
                           "pita_hz_maks": ringkas["pita_hz_maks"], "tanpa_bn": bool(a.tanpa_bn),
                           "epoch": a.epoch, "batch": a.batch, "lr": a.lr, "wd": a.wd, "dropout": a.dropout}
        hasil["metrik"]["val_mae"] = ringkas["val_mae"]
        hasil["jendela_salah"] = ringkas["jendela_salah"]
        hasil["pola_kesalahan"] = ringkas["pola_kesalahan"]
        arsip = out / "ablation"
        arsip.mkdir(parents=True, exist_ok=True)
        (arsip / f"{a.tag}.json").write_text(json.dumps(hasil, indent=2) + "\n", encoding="utf-8")
        np.save(arsip / f"{a.tag}_pred_val.npy", np.asarray(pred_val))
        print(f"arsip ablation -> results/{NIM}/ablation/{a.tag}.json", flush=True)


if __name__ == "__main__":
    main()
