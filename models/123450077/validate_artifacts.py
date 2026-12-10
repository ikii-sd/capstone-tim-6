"""Validasi lokal artefak Autoencoder Sprint 2."""

import hashlib
import json
import math
import os

from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np

from run_sprint2 import AKAR, OUTPUT, muat_non_test
from summarize_sprint2 import main as validasi_sprint2

from src.common import evaluate, manifest, split
from src.protokol import data


def periksa(kondisi, pesan):
    if not kondisi:
        raise ValueError(pesan)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    folder = AKAR / "results" / "123450077"

    path_metrics = folder / "metrics.json"
    path_pred = folder / "pred_val.npy"

    final = OUTPUT / "E1-W0-ep40" / "seed_1"

    periksa(
        os.environ.get("DATA_SINTETIS") != "1",
        "Data sintetis tidak boleh digunakan"
    )

    # Validasi seluruh eksperimen Sprint 2.
    validasi_sprint2()

    hasil = json.loads(
        path_metrics.read_text(encoding="utf-8")
    )

    m = manifest.baca()

    expected = manifest.data_hash(
        f"split:{split.SEED_SPLIT}".encode()
    )

    periksa(
        m["data_hash"] == expected == hasil["data_hash"],
        "Data hash tidak sesuai"
    )

    periksa(
        len(expected) == 32
        and all(c in "0123456789abcdef" for c in expected),
        "Format hash tidak valid"
    )

    periksa(
        type(hasil["seed"]) is int and hasil["seed"] == 1,
        "Seed artefak utama harus 1"
    )

    periksa(
        hasil["model"] == "ae",
        "Identitas model tidak sesuai"
    )

    periksa(
        isinstance(hasil["perangkat"], str)
        and bool(hasil["perangkat"].strip()),
        "Perangkat tidak valid"
    )

    periksa(
        math.isfinite(hasil["durasi_detik"])
        and hasil["durasi_detik"] >= 0,
        "Durasi tidak valid"
    )

    # Artefak utama harus identik dengan seed 1 final.
    periksa(
        sha256(path_metrics)
        == sha256(final / "metrics.json"),
        "Metrics utama berbeda dari konfigurasi akhir seed 1"
    )

    periksa(
        sha256(path_pred)
        == sha256(final / "pred_val.npy"),
        "Prediksi utama berbeda dari konfigurasi akhir seed 1"
    )

    # Verifikasi CSV sesi asli.
    sesi = data._folder_sesi()

    for nama in m["berkas"]:
        asli = sesi / Path(nama).name
        lokal = AKAR / nama

        periksa(
            sha256(asli) == sha256(lokal),
            f"CSV sesi berbeda: {nama}"
        )

    # Memuat train dan validation tanpa fitur test.
    _, _, _, y_val = muat_non_test()

    pred = np.load(
        path_pred,
        allow_pickle=False
    )

    periksa(
        pred.shape == y_val.shape,
        "Ukuran prediksi tidak sesuai"
    )

    periksa(
        pred.dtype.kind in "iu",
        "Prediksi harus integer"
    )

    periksa(
        np.isin(pred, range(4)).all(),
        "Label prediksi di luar kelas 0-3"
    )

    ulang = evaluate.metrik_klasifikasi(y_val, pred)

    metrik = {
        "val_acc": round(float(ulang["acc"]), 6),
        "val_macro_f1": round(
            float(ulang["macro_f1"]), 6
        ),
        "val_mae": round(
            float(np.abs(y_val - pred).mean()), 6
        )
    }

    periksa(
        hasil["metrik"] == metrik,
        "Metrik hasil hitung ulang tidak sesuai"
    )

    periksa(
        hasil["n_val"] == len(y_val) == 432,
        "Jumlah validasi tidak sesuai"
    )

    periksa(
        hasil["n_test"] == 0,
        "Data test tidak boleh dievaluasi"
    )

    latih, val, uji = data.bagi_ulangan(
        range(1, 13),
        seed=split.SEED_SPLIT
    )

    data.periksa_kebocoran(
        np.asarray(latih),
        np.asarray(val),
        np.asarray(uji)
    )

    periksa(
        sorted(latih) == [3, 4, 5, 6, 8, 11, 12],
        "Split training berubah"
    )

    periksa(
        sorted(val) == [1],
        "Split validation berubah"
    )

    periksa(
        sorted(uji) == [2, 7, 9, 10],
        "Split test berubah"
    )

    summary = json.loads(
        (OUTPUT / "summary.json").read_text(
            encoding="utf-8"
        )
    )

    validation = json.loads(
        (OUTPUT / "validation.json").read_text(
            encoding="utf-8"
        )
    )

    periksa(
        summary["seeds"] == [1, 2, 3],
        "Seed konfigurasi akhir tidak lengkap"
    )

    periksa(
        summary["data_hash"] == expected,
        "Hash summary tidak sesuai"
    )

    periksa(
        validation["status"] == "PASS"
        and validation["jumlah_eksperimen"] == 6,
        "Validasi eksperimen belum lengkap"
    )

    waktu = datetime.now(
        timezone(timedelta(hours=7))
    ).isoformat()

    laporan = {
        "status": "PASS",
        "jenis": "Validasi lokal Autoencoder Sprint 2",
        "sprint": 2,
        "waktu_wib": waktu,
        "model": "ae",
        "konfigurasi_akhir": "E1-W0-ep40",
        "seed_artefak_utama": 1,
        "seeds": [1, 2, 3],
        "sesi": sesi.name,
        "manifest_data_hash": m["data_hash"],
        "computed_evaluator_hash": expected,
        "metrics_data_hash": hasil["data_hash"],
        "parameter_hash": f"split:{split.SEED_SPLIT}",
        "csv_sesi_sesuai_manifest": True,
        "metrics_sha256": sha256(path_metrics),
        "pred_sha256": sha256(path_pred),
        "metrik_tersimpan": hasil["metrik"],
        "metrik_hitung_ulang": metrik,
        "mean_std": summary["mean_std"],
        "jumlah_eksperimen_valid": 6,
        "n_val": len(y_val),
        "n_test": 0,
        "kelas_prediksi": np.unique(pred).tolist(),
        "ulangan_latih": sorted(latih),
        "ulangan_validasi": sorted(val),
        "ulangan_uji": sorted(uji),
        "kebocoran_ulangan": False,
        "fitur_test_diproses": False
    }

    output = folder / "artifact_validation.json"

    output.write_text(
        json.dumps(laporan, indent=2) + "\n",
        encoding="utf-8"
    )

    statistik = summary["mean_std"]

    md = f"""# Validasi Artefak Autoencoder Sprint 2

- Status: PASS
- Waktu: {waktu}
- Sesi: {sesi.name}
- Data hash: `{expected}`
- Konfigurasi akhir: E1-W0-ep40
- Seed artefak utama: 1
- Seed konfigurasi akhir: 1, 2, 3
- Jumlah eksperimen valid: 6
- Jumlah validation: 432 per seed
- Jumlah test: 0

## Metrik artefak utama

| Metrik | Nilai |
|---|---:|
| Accuracy | {metrik["val_acc"]:.6f} |
| Macro F1 | {metrik["val_macro_f1"]:.6f} |
| MAE | {metrik["val_mae"]:.6f} |

## Hasil tiga seed

| Metrik | Mean | Standard deviation |
|---|---:|---:|
| Accuracy | {statistik["val_acc"]["mean"]:.6f} | {statistik["val_acc"]["std"]:.6f} |
| Macro F1 | {statistik["val_macro_f1"]["mean"]:.6f} | {statistik["val_macro_f1"]["std"]:.6f} |
| MAE | {statistik["val_mae"]["mean"]:.6f} | {statistik["val_mae"]["std"]:.6f} |
| Durasi (s) | {statistik["durasi_detik"]["mean"]:.6f} | {statistik["durasi_detik"]["std"]:.6f} |

Standard deviation menggunakan ddof=1.

## Pemeriksaan

- PASS: Data hash sesuai MANIFEST dan evaluator.
- PASS: Ketujuh CSV identik dengan sesi asli.
- PASS: Seluruh enam eksperimen tervalidasi.
- PASS: Artefak utama identik dengan seed 1 final.
- PASS: Metrik sesuai perhitungan ulang.
- PASS: Konfigurasi akhir konsisten pada tiga seed.
- PASS: Tidak terdapat kebocoran pembagian ulangan.
- PASS: Fitur test tidak diproses oleh validator.
- PASS: Tidak terdapat evaluasi data test.

## Keterbatasan

Validasi dilakukan pada satu sesi dataset.
Performa AE masih di bawah baseline Random Forest.
Perbedaan hash pada backlog #24 masih menunggu konfirmasi.

## Referensi artefak

- `sprint2/summary.json`
- `sprint2/validation.json`
- `artifact_validation.json`
"""

    (folder / "artifact_validation.md").write_text(
        md,
        encoding="utf-8"
    )

    print("\n=== VALIDASI ARTEFAK UTAMA ===")
    print("PASS: Validasi lokal Autoencoder Sprint 2")
    print("DATA_HASH:", expected)
    print("ACCURACY:", metrik["val_acc"])
    print("MACRO F1:", metrik["val_macro_f1"])
    print("MAE:", metrik["val_mae"])
    print("N_VAL:", len(y_val))
    print("N_TEST: 0")
    print("LAPORAN:", output)


if __name__ == "__main__":
    main()