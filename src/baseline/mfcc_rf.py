
"""Baseline non-DL: MFCC mean/std + Random Forest.

Sprint 2 menambahkan opsi ablation dan arsip varian, dan mengubah satu nilai bawaan:
jumlah koefisien MFCC dari 13 menjadi 26. Ablation N2 menaikkan val_acc dari 0,9097 ke
0,9907 pada seed 1 (kesalahan 39 -> 4 jendela dari 432); rinciannya di
reports/baseline/SPRINT-2-NONDL.md. Nilai 40 koefisien justru lebih buruk (0,9606),
jadi 26 bukan sekadar "makin banyak makin baik".

    python -m src.baseline.mfcc_rf --seed 1
    python -m src.baseline.mfcc_rf --seed 1 --tag N0 --n-mfcc 13
    python -m src.baseline.mfcc_rf --seed 1 --tag N1 --bobot-kelas
    python -m src.baseline.mfcc_rf --seed 1 --tag N3 --tanpa-std

Dengan --tag, salinan metrik varian disimpan di results/baseline/ablation/<tag>.json dan
artefak resmi (metrics.json, pred_val.npy) dipulihkan sesudahnya, sehingga run ablation
tidak menimpa konfigurasi akhir yang dibandingkan dengan HEAD.
"""

import argparse
import json
import os
import time
from pathlib import Path

import librosa
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, mean_absolute_error, f1_score

from src.common.manifest import data_hash
from src.common.split import SEED_SPLIT
from src.protokol import data as protokol


def ekstrak_fitur(jendela, n_mfcc: int = 13, pakai_std: bool = True):
    """n_mfcc MFCC: mean (+ std bila pakai_std) = n_mfcc atau 2*n_mfcc fitur per jendela."""
    fitur = []
    for audio in jendela:
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=protokol.SR,
            n_mfcc=n_mfcc,
            n_fft=protokol.N_FFT,
            hop_length=protokol.HOP,
            n_mels=protokol.N_MEL,
            fmin=protokol.FMIN,
            fmax=protokol.FMAX,
            htk=True,
        )
        bagian = [mfcc.mean(axis=1)]
        if pakai_std:
            bagian.append(mfcc.std(axis=1))
        fitur.append(np.concatenate(bagian))
    return np.asarray(fitur, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--sintetis", action="store_true")
    parser.add_argument("--n-mfcc", type=int, default=26,
                        help="jumlah koefisien MFCC; bawaan 26 (konfigurasi akhir Sprint 2; "
                             "Sprint 1 memakai 13)")
    parser.add_argument("--tanpa-std", action="store_true",
                        help="ablation fitur: hanya mean tiap koefisien, tanpa std")
    parser.add_argument("--bobot-kelas", action="store_true",
                        help="ablation: class_weight='balanced' pada Random Forest")
    parser.add_argument("--pohon", type=int, default=200, help="n_estimators Random Forest")
    parser.add_argument("--tag", default=None,
                        help="nama varian ablation; salinan metrik disimpan di "
                             "results/baseline/ablation/<tag>.json")
    args = parser.parse_args()

    if args.n_mfcc < 2:
        parser.error("--n-mfcc minimal 2")

    mulai = time.perf_counter()

    if args.sintetis:
        rekaman = protokol.rekaman_sintetis()
    else:
        if os.environ.get("DATA_SINTETIS") == "1":
            raise RuntimeError(
                "DATA_SINTETIS=1 aktif. Nonaktifkan untuk evaluasi primer."
            )
        rekaman = protokol._baca_sesi()

    X, y, grup = [], [], []

    for r in rekaman:
        jendela = protokol.potong(r["audio"])
        if len(jendela) == 0:
            continue

        X.append(ekstrak_fitur(jendela, args.n_mfcc, not args.tanpa_std))
        y.extend([r["y"]] * len(jendela))
        grup.extend([r["ulangan"]] * len(jendela))

    X = np.concatenate(X)
    y = np.asarray(y, dtype=np.int64)
    grup = np.asarray(grup)

    latih, val, uji = protokol.bagi_ulangan(
        grup, seed=SEED_SPLIT
    )

    m_latih = np.isin(grup, latih)
    m_val = np.isin(grup, val)
    m_uji = np.isin(grup, uji)

    protokol.periksa_kebocoran(
        grup[m_latih], grup[m_val], grup[m_uji]
    )

    print(f"fitur {X.shape[1]} per jendela "
          f"({args.n_mfcc} MFCC, {'mean+std' if not args.tanpa_std else 'mean saja'}); "
          f"latih {int(m_latih.sum())}, val {int(m_val.sum())}", flush=True)

    model = RandomForestClassifier(
        n_estimators=args.pohon,
        random_state=args.seed,
        class_weight="balanced" if args.bobot_kelas else None,
        n_jobs=-1,
    )
    model.fit(X[m_latih], y[m_latih])

    pred = model.predict(X[m_val])

    # Pola kesalahan, untuk dibandingkan dengan jalur DL pada tabel komparasi.
    salah = {}
    for b, p in zip(y[m_val], pred):
        if b != p:
            salah[f"{int(b)}->{int(p)}"] = salah.get(f"{int(b)}->{int(p)}", 0) + 1
    salah = dict(sorted(salah.items(), key=lambda kv: -kv[1]))

    metrik = {
        "val_acc": round(float(accuracy_score(y[m_val], pred)), 6),
        "val_mae": round(float(mean_absolute_error(y[m_val], pred)), 6),
        "val_macro_f1": round(
            float(f1_score(y[m_val], pred, average="macro")), 6
        ),
    }

    hasil = {
        "metrik": metrik,
        "seed": args.seed,
        "data_hash": data_hash(f"split:{SEED_SPLIT}".encode()),
        "perangkat": "cpu laptop",
        # Nama model dipakai sebagai identitas tetap oleh src/baseline/validate_artifacts.py
        # dan tidak boleh berubah; konfigurasi fitur dicatat pada kunci terpisah di bawah.
        "model": "mfcc_mean_std_random_forest",
        "n_mfcc": args.n_mfcc,
        "n_fitur": int(X.shape[1]),
        "bobot_kelas": bool(args.bobot_kelas),
        "n_val": int(m_val.sum()),
        "n_test": 0,
        "durasi_detik": round(time.perf_counter() - mulai, 1),
    }

    print(f"jendela salah {int((y[m_val] != pred).sum())}/{int(m_val.sum())} | pola {salah}",
          flush=True)

    if args.sintetis:
        print("HASIL SIMULASI (bukan evaluasi resmi)")
        print(json.dumps(hasil, indent=2))
        return

    folder = Path("results/baseline")
    folder.mkdir(parents=True, exist_ok=True)

    # Run ber-tag adalah varian ablation, bukan konfigurasi akhir: artefak resmi disimpan
    # dulu lalu dipulihkan, supaya "Periksa artefak" tetap membandingkan konfigurasi akhir
    # dengan HEAD.
    cadangan = {}
    if args.tag:
        for nama in ("metrics.json", "pred_val.npy"):
            berkas = folder / nama
            if berkas.exists():
                cadangan[nama] = berkas.read_bytes()

    (folder / "metrics.json").write_text(
        json.dumps(hasil, indent=2) + "\n",
        encoding="utf-8",
    )
    np.save(folder / "pred_val.npy", pred)

    print(json.dumps(hasil, indent=2))

    if args.tag:
        arsip_hasil = dict(hasil)
        arsip_hasil["tag"] = args.tag
        arsip_hasil["varian"] = {
            "n_mfcc": args.n_mfcc,
            "pakai_std": not args.tanpa_std,
            "n_fitur": int(X.shape[1]),
            "bobot_kelas": bool(args.bobot_kelas),
            "pohon": args.pohon,
        }
        arsip_hasil["jendela_salah"] = int((y[m_val] != pred).sum())
        arsip_hasil["pola_kesalahan"] = salah

        arsip = folder / "ablation"
        arsip.mkdir(parents=True, exist_ok=True)
        (arsip / f"{args.tag}.json").write_text(
            json.dumps(arsip_hasil, indent=2) + "\n", encoding="utf-8"
        )
        np.save(arsip / f"{args.tag}_pred_val.npy", pred)
        print(f"arsip ablation -> results/baseline/ablation/{args.tag}.json", flush=True)

        for nama, isi in cadangan.items():
            (folder / nama).write_bytes(isi)
        if cadangan:
            print(f"artefak resmi dipulihkan: {', '.join(sorted(cadangan))} "
                  "(run ber-tag tidak menimpanya)", flush=True)
        else:
            print("PERINGATAN: belum ada artefak resmi untuk dipulihkan; "
                  "jalankan konfigurasi akhir tanpa --tag sebelum commit.", flush=True)


if __name__ == "__main__":
    main()
