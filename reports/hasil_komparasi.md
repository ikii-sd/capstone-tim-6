# Hasil komparasi — Demo Sprint 1 Tim 6

## Snapshot artefak validasi

Tabel utama dirakit dari `results/<nim>/metrics.json` yang tersimpan pada commit
`e9d4b3404d46bd6e392c4af686b492aa3fc1056d`. Penyusunan tabel ini tidak menjalankan training ulang.
Metrik Transformer diperbarui pada commit `ad4673d`.
Setiap baris mewakili satu artefak dan seed yang tercantum, bukan rerata tiga seed.

Seluruh artefak pada tabel menggunakan `data_hash`
`ffcb1966eec8bf6b285607a0e19e97c0`, dengan 432 sampel validasi dan `n_test = 0`.
Data uji belum dievaluasi. Durasi dicatat sesuai artefak; perangkat TL berbeda
dari model lain sehingga durasi tidak dibandingkan sebagai tolok ukur kecepatan yang setara.

| NIM | Model | Seed | val_acc | val_macro_f1 | Durasi (s) | Perangkat | Sumber |
|---|---|---|---|---|---|---|---|
| baseline | MFCC + Random Forest | 2026 | 0.912037 | 0.895914 | 63.90 | cpu laptop | [metrics.json](../results/baseline/metrics.json) |
| 122450048 | CNN | 3 | 0.997685 | 0.998439 | 299.30 | cpu laptop | [metrics.json](../results/122450048/metrics.json) |
| 122450138 | Transfer Learning | 1 | 0.942130 | 0.940936 | 72.20 | NVIDIA GeForce GTX 1650 | [metrics.json](../results/122450138/metrics.json) |
| 123450077 | Autoencoder | 1 | 0.738426 | 0.775304 | 112.40 | cpu laptop | [metrics.json](../results/123450077/metrics.json) |
| 123450110 | Transformer | 1 | 0.949074 | 0.932296 | 100.60 | cpu laptop | [metrics.json](../results/123450110/metrics.json) |

Baseline adalah Random Forest dengan fitur MFCC mean dan standard deviation
(`model: mfcc_mean_std_random_forest`), bukan MLP.

## Riwayat tabel sebelum pembaruan

Tabel berikut dipertahankan dari laporan sebelumnya untuk menjaga riwayat
CNN seed 1–3. Angka dan durasi historis ini tidak menggantikan snapshot artefak
di atas; durasi CNN seed 3 pada artefak terbaru adalah 299,30 detik.
Label baseline diperbaiki dan `nan` untuk hasil uji yang belum tersedia ditampilkan sebagai —.

| NIM | Model | Seed | val_acc | val_macro_f1 | test_acc | Durasi (s) | Perangkat |
|---|---|---|---|---|---|---|---|
| baseline | MFCC + Random Forest | 2026 | 0.9120 | 0.8959 | — | 64 | cpu laptop |
| 123450110 | Transformer | 1 | 0.9491 | 0.9323 | — | 35 | cpu laptop |
| 122450048 | CNN | 1 | 0.9977 | 0.9976 | — | 272 | cpu laptop |
| 122450048 | CNN | 2 | 1.0000 | 1.0000 | — | 271 | cpu laptop |
| 122450048 | CNN | 3 | 0.9977 | 0.9984 | — | 272 | cpu laptop |

## Memperbarui laporan

`python run_all.py` menjalankan model dan menulis ulang laporan ini.
Dengan opsi `--hanya`, tabel yang dibangkitkan hanya memuat model yang dijalankan
serta baseline yang tersimpan; perintah Transformer saja tidak menghasilkan tabel
lengkap empat model. Simpan snapshot ini sebelum menjalankan ulang.
Keberhasilan eksekusi seluruh model sekaligus belum dikonfirmasi pada demo ini.
