
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[3]
FOLDER = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT))
from src.protokol import data

CHECKPOINT = FOLDER / "best_model.pt"
ONNX_FILE = FOLDER / "cnn_b0.onnx"
ONNX_DATA = FOLDER / "cnn_b0.onnx.data"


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
        nn.Dropout(0.3),
        nn.Linear(256, 4),
    )


def muat_validasi():
    """Muat fitur dan metadata berdasarkan pembagian protokol."""
    X, y, grup, metadata = [], [], [], []

    for rekaman in data._baca_sesi():
        jendela = data.potong(rekaman["audio"])

        if len(jendela) == 0:
            continue

        fitur = data.log_mel(jendela)
        X.append(fitur)

        y.extend([rekaman["y"]] * len(jendela))
        grup.extend([rekaman["ulangan"]] * len(jendela))

        metadata.extend([
            {
                "ulangan": int(rekaman["ulangan"]),
                "kondisi": str(
                    rekaman.get("condition", rekaman.get("kondisi", ""))
                ),
                "indeks_jendela": i + 1,
            }
            for i in range(len(jendela))
        ])

    X = np.concatenate(X).astype(np.float32)
    y = np.asarray(y, dtype=np.int64)
    grup = np.asarray(grup)

    id_latih, id_val, id_uji = data.bagi_ulangan(grup)

    m_latih = np.isin(grup, id_latih)
    m_val = np.isin(grup, id_val)
    m_uji = np.isin(grup, id_uji)

    data.periksa_kebocoran(
        grup[m_latih],
        grup[m_val],
        grup[m_uji],
    )

    rerata = X[m_latih].mean(axis=(0, 2), keepdims=True)
    simpang = X[m_latih].std(axis=(0, 2), keepdims=True) + 1e-6

    X_val = ((X[m_val] - rerata) / simpang).astype(np.float32)
    y_val = y[m_val]

    metadata_val = [
        item for item, mask in zip(metadata, m_val) if mask
    ]

    # Audio tidak disimpan seluruhnya; ambil satu jendela validasi
    # untuk pengukuran latensi end-to-end.
    audio_2s = None

    for rekaman in data._baca_sesi():
        if rekaman["ulangan"] in set(id_val):
            jendela = data.potong(rekaman["audio"])
            if len(jendela):
                audio_2s = jendela[0].copy()
                break

    if audio_2s is None:
        raise RuntimeError("Tidak ditemukan audio untuk validasi.")

    return X_val, y_val, audio_2s, rerata, simpang, metadata_val


def ukur_latensi(fungsi, jumlah=100, pemanasan=10):
    for _ in range(pemanasan):
        fungsi()

    waktu = []

    for _ in range(jumlah):
        awal = time.perf_counter_ns()
        fungsi()
        akhir = time.perf_counter_ns()

        waktu.append((akhir - awal) / 1_000_000)

    return {
        "median_ms": float(np.median(waktu)),
        "p95_ms": float(np.percentile(waktu, 95)),
        "rata_rata_ms": float(np.mean(waktu)),
        "ulangan": jumlah,
    }


def main():
    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)

    if not ONNX_FILE.exists():
        raise FileNotFoundError(ONNX_FILE)

    torch.set_num_threads(1)

    print("Memuat data validasi sesuai protokol...")

    X_val, y_val, audio_2s, rerata, simpang, metadata_val = (
        muat_validasi()
    )

    print("Jumlah sampel validasi:", len(X_val))

    print("\nMemuat model PyTorch...")

    model = bangun_model()
    state = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state)
    model.eval()

    X_tensor = torch.from_numpy(X_val[:, None])

    with torch.no_grad():
        pred_torch = model(X_tensor).argmax(dim=1).numpy()

    print("Membuka ONNX Runtime CPU...")

    session = ort.InferenceSession(
        str(ONNX_FILE),
        providers=["CPUExecutionProvider"],
    )

    nama_input = session.get_inputs()[0].name
    nama_output = session.get_outputs()[0].name

    # Inferensi satu sampel per pemanggilan ONNX.
    pred_onnx = np.concatenate([
        session.run(
            [nama_output],
            {nama_input: X_val[i:i + 1, None]},
        )[0].argmax(axis=1)
        for i in range(len(X_val))
    ])

    # Pilih maksimal lima contoh validasi.
    indeks_contoh = []

    salah = np.where(pred_onnx != y_val)[0]
    indeks_contoh.extend(salah[:2].tolist())

    for kelas in range(4):
        kandidat = np.where(y_val == kelas)[0]

        if len(kandidat):
            indeks = int(kandidat[0])

            if indeks not in indeks_contoh:
                indeks_contoh.append(indeks)

    for i in range(len(y_val)):
        if len(indeks_contoh) >= 5:
            break

        if i not in indeks_contoh:
            indeks_contoh.append(i)

    contoh = []

    for i in indeks_contoh[:5]:
        contoh.append({
            **metadata_val[i],
            "label_sebenarnya": int(y_val[i]),
            "prediksi_onnx": int(pred_onnx[i]),
            "benar": bool(pred_onnx[i] == y_val[i]),
        })

    file_contoh = FOLDER / "validation_examples.json"

    file_contoh.write_text(
        json.dumps(contoh, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("\nLima contoh inferensi validasi:")
    print(json.dumps(contoh, indent=2, ensure_ascii=False))
    print("Contoh tersimpan:", file_contoh)

    sama = np.array_equal(pred_torch, pred_onnx)
    berbeda = int(np.sum(pred_torch != pred_onnx))

    print("\nPerbandingan prediksi:")
    print("Prediksi identik:", sama)
    print("Jumlah prediksi berbeda:", berbeda, "/", len(y_val))
    print("Akurasi ONNX:", float(np.mean(pred_onnx == y_val)))

    fitur_satu = X_val[0:1, None]

    def inferensi_model():
        session.run(
            [nama_output],
            {nama_input: fitur_satu},
        )

    def inferensi_end_to_end():
        fitur = data.log_mel(audio_2s[None])
        fitur = ((fitur - rerata) / simpang).astype(np.float32)

        session.run(
            [nama_output],
            {nama_input: fitur[:, None]},
        )

    print("\nMengukur latensi CPU...")

    latensi_model = ukur_latensi(inferensi_model)
    latensi_e2e = ukur_latensi(inferensi_end_to_end)

    ukuran = ONNX_FILE.stat().st_size

    if ONNX_DATA.exists():
        ukuran += ONNX_DATA.stat().st_size

    hasil = {
        "model": "CNN B0 ONNX",
        "n_validasi": int(len(y_val)),
        "prediksi_identik_dengan_pytorch": bool(sama),
        "prediksi_berbeda": berbeda,
        "akurasi_onnx": float(np.mean(pred_onnx == y_val)),
        "ukuran_total_artefak_kb": round(ukuran / 1024, 2),
        "latensi_model_saja": latensi_model,
        "latensi_end_to_end_logmel_2_detik": latensi_e2e,
        "perangkat": "CPU",
        "data_test_digunakan": 0,
    }

    keluaran = FOLDER / "benchmark_results.json"

    keluaran.write_text(
        json.dumps(hasil, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nHASIL BENCHMARK")
    print(json.dumps(hasil, indent=2))
    print("\nHasil tersimpan:", keluaran)


if __name__ == "__main__":
    main()
