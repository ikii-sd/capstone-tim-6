# Validasi Artefak Autoencoder Sprint 2

- Status: PASS
- Waktu: 2026-12-07T22:44:12.938916+07:00
- Sesi: sesi-20261113-200606
- Data hash: `ffcb1966eec8bf6b285607a0e19e97c0`
- Konfigurasi akhir: E1-W0-ep40
- Seed artefak utama: 1
- Seed konfigurasi akhir: 1, 2, 3
- Jumlah eksperimen valid: 6
- Jumlah validation: 432 per seed
- Jumlah test: 0

## Metrik artefak utama

| Metrik | Nilai |
|---|---:|
| Accuracy | 0.780093 |
| Macro F1 | 0.820948 |
| MAE | 0.219907 |

## Hasil tiga seed

| Metrik | Mean | Standard deviation |
|---|---:|---:|
| Accuracy | 0.787037 | 0.022798 |
| Macro F1 | 0.825252 | 0.028831 |
| MAE | 0.212963 | 0.022798 |
| Durasi (s) | 107.043333 | 3.945698 |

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
