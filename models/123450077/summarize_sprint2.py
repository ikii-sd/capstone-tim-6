"""Rekap dan validasi eksperimen AE Sprint 2."""

import json
import hashlib
import numpy as np

from run_sprint2 import (
    AKAR, OUTPUT, periksa_hash, muat_non_test
)

from src.common import evaluate, manifest
from src.protokol import data


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    data_hash = periksa_hash()

    # Verifikasi CSV repository terhadap sesi asli.
    sesi = data._folder_sesi()

    for nama in manifest.baca()["berkas"]:
        repo_file = AKAR / nama
        sesi_file = sesi / repo_file.name

        assert sha256(repo_file) == sha256(sesi_file), nama

        print("PASS CSV:", nama)

    # Memuat train dan validation saja.
    _, _, _, yva = muat_non_test()

    daftar = [
        ("E0-W0", 1),
        ("E1-W0", 1),
        ("E1-W1", 1),
        ("E1-W0-ep40", 1),
        ("E1-W0-ep40", 2),
        ("E1-W0-ep40", 3),
    ]

    hasil_akhir = []
    config_akhir = None
    validasi = []

    for varian, seed in daftar:
        folder = OUTPUT / varian / f"seed_{seed}"

        hasil = json.loads(
            (folder / "metrics.json").read_text(
                encoding="utf-8"
            )
        )

        config = json.loads(
            (folder / "config.json").read_text(
                encoding="utf-8"
            )
        )

        pred = np.load(
            folder / "pred_val.npy",
            allow_pickle=False
        )

        assert hasil["seed"] == seed
        assert config["seed"] == seed
        assert hasil["model"] == "ae"
        assert hasil["data_hash"] == data_hash
        assert hasil["n_val"] == len(yva) == 432
        assert hasil["n_test"] == 0

        assert pred.shape == yva.shape
        assert np.issubdtype(pred.dtype, np.integer)
        assert np.isin(pred, range(4)).all()

        assert np.isfinite(hasil["durasi_detik"])
        assert hasil["durasi_detik"] >= 0

        metrik = evaluate.metrik_klasifikasi(
            yva, pred
        )

        aktual = {
            "val_acc": round(metrik["acc"], 6),
            "val_macro_f1": round(
                metrik["macro_f1"], 6
            ),
            "val_mae": round(
                float(np.abs(yva - pred).mean()), 6
            )
        }

        assert hasil["metrik"] == aktual, varian

        assert config["window_seconds"] == 2
        assert config["stride_seconds"] == 1
        assert config["epoch_pretrain"] == 10
        assert config["batch_size"] == 128
        assert config["learning_rate"] == 0.001
        assert config["weight_decay"] == 0.0001
        assert config["split_seed"] == 2026

        if varian == "E1-W0-ep40":
            assert config["encoder"] == "E1"
            assert config["class_weight"] == "W0"
            assert config["epoch_classifier"] == 40

            tanpa_seed = {
                k: v for k, v in config.items()
                if k != "seed"
            }

            if config_akhir is None:
                config_akhir = tanpa_seed

            assert config_akhir == tanpa_seed

            hasil_akhir.append(hasil)

        else:
            encoder, weight = varian.split("-")

            assert config["encoder"] == encoder
            assert config["class_weight"] == weight
            assert config["epoch_classifier"] == 20

        validasi.append({
            "varian": varian,
            "seed": seed,
            "status": "PASS",
            "metrics_sha256": sha256(
                folder / "metrics.json"
            ),
            "pred_sha256": sha256(
                folder / "pred_val.npy"
            ),
            "config_sha256": sha256(
                folder / "config.json"
            )
        })

        print(f"PASS: {varian} seed {seed}")

    assert len(hasil_akhir) == 3

    ringkasan = {}

    for nama in [
        "val_acc",
        "val_macro_f1",
        "val_mae",
        "durasi_detik"
    ]:
        nilai = [
            h["durasi_detik"]
            if nama == "durasi_detik"
            else h["metrik"][nama]
            for h in hasil_akhir
        ]

        ringkasan[nama] = {
            "mean": round(float(np.mean(nilai)), 6),
            "std": round(
                float(np.std(nilai, ddof=1)), 6
            )
        }

    summary = {
        "model": "ae",
        "sprint": 2,
        "konfigurasi_akhir": "E1-W0-ep40",
        "config": config_akhir,
        "data_hash": data_hash,
        "seeds": [1, 2, 3],
        "n_val_per_seed": 432,
        "n_test": 0,
        "std_ddof": 1,
        "hasil_per_seed": hasil_akhir,
        "mean_std": ringkasan
    }

    laporan = {
        "status": "PASS",
        "data_hash": data_hash,
        "jumlah_eksperimen": len(validasi),
        "n_test": 0,
        "validasi": validasi
    }

    for nama, isi in [
        ("summary.json", summary),
        ("validation.json", laporan)
    ]:
        (OUTPUT / nama).write_text(
            json.dumps(isi, indent=2) + "\n",
            encoding="utf-8"
        )

    print("\n=== MEAN DAN STANDARD DEVIATION ===")
    print(json.dumps(ringkasan, indent=2))

    print("\nPASS: Seluruh artefak AE Sprint 2")


if __name__ == "__main__":
    main()