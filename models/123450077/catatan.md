---

# Sprint 2 — Penyempurnaan Autoencoder dan Ablation

## 1. Identitas eksperimen

- Backlog: #22
- Nama: Wan Nashwa Alhasni Yuska
- NIM: 123450077
- Model: Convolutional Autoencoder (AE)
- Tim: 6
- Dataset: sesi-20261113-200606
- Data hash: `ffcb1966eec8bf6b285607a0e19e97c0`
- Perangkat: CPU laptop

## 2. Evaluasi Sprint 1

Hasil Autoencoder Sprint 1 dengan seed 1:

| Metrik | Hasil |
|---|---:|
| Accuracy | 0.738426 |
| Macro F1 | 0.775304 |
| MAE | 0.261574 |
| Durasi | 112.40 detik |

Performa AE Sprint 1 masih berada di bawah baseline Random Forest. Oleh karena itu, penyempurnaan dilakukan melalui pengujian strategi pelatihan encoder, penggunaan bobot kelas, dan penambahan epoch classifier.

## 3. Dataset dan protokol eksperimen

Eksperimen Sprint 2 menggunakan dataset yang sama dengan Sprint 1 tanpa pengambilan data baru maupun perubahan pembagian data.

| Pembagian | Ulangan | Jumlah jendela |
|---|---|---:|
| Training | 3, 4, 5, 6, 8, 11, 12 | 3024 |
| Validation | 1 | 432 |
| Test | 2, 7, 9, 10 | 1728 (tidak digunakan) |

Parameter preprocessing:

- Sample rate: 16000 Hz.
- Panjang jendela: 2 detik.
- Stride: 1 detik.
- Jumlah mel bands: 64.
- FFT: 1024.
- Hop length: 320.
- Dimensi fitur: 64 × 101.
- Normalisasi dihitung hanya dari data training.
- Seed pembagian dataset: 2026.

Data test tidak digunakan untuk training, pemilihan hyperparameter, maupun evaluasi selama eksperimen Sprint 2.

Distribusi kelas training:

| Kelas | Jumlah jendela | Persentase |
|---|---:|---:|
| 0 | 252 | 8.33% |
| 1 | 1008 | 33.33% |
| 2 | 1260 | 41.67% |
| 3 | 504 | 16.67% |

Ketidakseimbangan distribusi kelas menjadi dasar pengujian balanced class weight.

## 4. Strategi pelatihan model

Pelatihan dilakukan dalam dua tahap. Tahap pertama merupakan pretraining Autoencoder selama 10 epoch menggunakan Mean Squared Error (MSE) untuk mempelajari representasi fitur log-mel.

Tahap kedua merupakan pelatihan classifier menggunakan Cross Entropy Loss. Pada tahap ini dilakukan pengujian encoder beku dan fine-tuning encoder. Decoder tidak diperbarui selama pelatihan classifier.

### Alasan pemilihan optimizer

Adam digunakan karena mampu menyesuaikan learning rate secara adaptif terhadap parameter model. Learning rate ditetapkan sebesar 0.001 dan batch size sebesar 128.

### Regularisasi

Weight decay sebesar 0.0001 digunakan untuk membatasi pertumbuhan bobot model. Tidak dilakukan penambahan dropout maupun perubahan arsitektur selama eksperimen ablation agar pengaruh variabel yang diuji dapat dibandingkan secara lebih terkontrol.

## 5. Ablation study

Seluruh eksperimen ablation menggunakan seed 1, dataset yang sama, pembagian data yang sama, dan parameter preprocessing yang sama.

### 5.1 Ablation 1 — Frozen encoder vs fine-tuning encoder

- E0: encoder dibekukan setelah pretraining dan hanya classifier yang dilatih.
- E1: encoder dan classifier dilatih bersama setelah pretraining.
- W0: Cross Entropy Loss tanpa class weight.

| Varian | Accuracy | Macro F1 | MAE | Durasi (s) |
|---|---:|---:|---:|---:|
| E0-W0 | 0.509259 | 0.289708 | 0.490741 | 47.04 |
| E1-W0 | 0.729167 | 0.757732 | 0.270833 | 72.98 |

Fine-tuning encoder meningkatkan Macro F1 sebesar 0.468024 dan menurunkan MAE sebesar 0.219908 dibandingkan frozen encoder.

Kesimpulan: fine-tuning encoder dipilih karena menghasilkan representasi fitur yang lebih sesuai dengan tugas klasifikasi jumlah alat bersuara pada data validasi.

### 5.2 Ablation 2 — Class weight

- W0: tanpa pembobotan kelas.
- W1: balanced class weight berdasarkan distribusi kelas training.

Bobot kelas dihitung menggunakan rumus:

`weight_c = N / (K × n_c)`

Keterangan:

- N: jumlah sampel training.
- K: jumlah kelas.
- n_c: jumlah sampel pada kelas c.

Bobot yang diperoleh untuk kelas 0, 1, 2, dan 3 adalah `[3.0, 0.75, 0.6, 1.5]`.

| Varian | Accuracy | Macro F1 | MAE | Durasi (s) |
|---|---:|---:|---:|---:|
| E1-W0 | 0.729167 | 0.757732 | 0.270833 | 72.98 |
| E1-W1 | 0.581019 | 0.610051 | 0.418981 | 71.51 |

Penggunaan balanced class weight menurunkan Macro F1 sebesar 0.147681 dan meningkatkan MAE sebesar 0.148148.

Kesimpulan: konfigurasi tanpa class weight dipilih karena menghasilkan performa validasi yang lebih baik pada eksperimen seed 1.

### 5.3 Eksperimen tambahan — Jumlah epoch classifier

Eksperimen tambahan dilakukan karena classification loss E1-W0 masih menunjukkan tren penurunan hingga epoch ke-20. Jumlah epoch classifier ditingkatkan menjadi 40 tanpa mengubah parameter lainnya.

| Varian | Epoch classifier | Accuracy | Macro F1 | MAE | Durasi (s) |
|---|---:|---:|---:|---:|---:|
| E1-W0 | 20 | 0.729167 | 0.757732 | 0.270833 | 72.98 |
| E1-W0-ep40 | 40 | 0.780093 | 0.820948 | 0.219907 | 108.27 |

Penambahan epoch meningkatkan Macro F1 sebesar 0.063216 dan menurunkan MAE sebesar 0.050926.

Kesimpulan: konfigurasi E1-W0 dengan 40 epoch classifier dipilih sebagai konfigurasi akhir berdasarkan hasil validasi seed 1.

## 6. Konfigurasi akhir

| Parameter | Nilai |
|---|---|
| Konfigurasi | E1-W0-ep40 |
| Encoder | Fine-tuning |
| Class weight | Off |
| Pretraining epoch | 10 |
| Classifier epoch | 40 |
| Reconstruction loss | MSE |
| Classification loss | Cross Entropy |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 128 |
| Weight decay | 0.0001 |
| Window | 2 detik |
| Stride | 1 detik |
| Seed | 1, 2, 3 |
| Perangkat | CPU laptop |

Konfigurasi dipilih berdasarkan Macro F1 yang lebih tinggi dan MAE yang lebih rendah pada data validation. Setelah konfigurasi ditetapkan, parameter yang sama digunakan untuk seed 2 dan seed 3.

## 7. Hasil tiga seed konfigurasi akhir

| Seed | Accuracy | Macro F1 | MAE | Durasi (s) |
|---|---:|---:|---:|---:|
| 1 | 0.780093 | 0.820948 | 0.219907 | 108.27 |
| 2 | 0.768519 | 0.798815 | 0.231481 | 102.63 |
| 3 | 0.812500 | 0.855993 | 0.187500 | 110.23 |
| Mean | 0.787037 | 0.825252 | 0.212963 | 107.043333 |
| Standard deviation | 0.022798 | 0.028831 | 0.022798 | 3.945698 |

Standar deviasi dihitung menggunakan standar deviasi sampel (`ddof=1`).

Ringkasan hasil:

- Accuracy: 78.70% ± 2.28 poin persentase.
- Macro F1: 82.53% ± 2.88 poin persentase.
- MAE: 0.212963 ± 0.022798.
- Durasi: 107.04 ± 3.95 detik.

Ketiga seed menggunakan 432 jendela validation dengan `n_test = 0`.

## 8. Perbandingan dengan Sprint 1 dan baseline

| Model | Accuracy | Macro F1 | MAE |
|---|---:|---:|---:|
| AE Sprint 1 (seed 1) | 0.738426 | 0.775304 | 0.261574 |
| AE Sprint 2 (seed 1) | 0.780093 | 0.820948 | 0.219907 |
| AE Sprint 2 (mean tiga seed) | 0.787037 | 0.825252 | 0.212963 |
| Random Forest baseline | 0.912037 | 0.8959 | 0.087963 |

Konfigurasi akhir AE Sprint 2 menunjukkan peningkatan pada ketiga seed dibandingkan hasil seed 1 Sprint 1. Rata-rata Macro F1 meningkat sebesar 4.99 poin persentase, sedangkan MAE menurun sekitar 18.58%.

Meskipun demikian, performa AE masih berada di bawah baseline Random Forest. Dengan demikian, hasil penyempurnaan belum memberikan dasar yang cukup untuk menyatakan AE lebih unggul daripada baseline non-DL.

## 9. Validasi artefak

Validasi dilakukan menggunakan `summarize_sprint2.py` dengan hasil sebagai berikut:

- Ketujuh CSV repository identik dengan CSV sesi asli berdasarkan SHA-256.
- Seluruh enam eksperimen berstatus PASS.
- Seluruh data hash sesuai dengan MANIFEST yang berlaku.
- Prediksi validation berjumlah 432 untuk setiap eksperimen.
- Seluruh prediksi berupa bilangan bulat dalam rentang kelas 0–3.
- Accuracy, Macro F1, dan MAE sesuai dengan hasil perhitungan ulang.
- Konfigurasi akhir identik pada ketiga seed, kecuali nilai seed.
- Tidak terdapat evaluasi terhadap data test.

Artefak eksperimen tersedia pada:

- `results/123450077/sprint2/E0-W0/`
- `results/123450077/sprint2/E1-W0/`
- `results/123450077/sprint2/E1-W1/`
- `results/123450077/sprint2/E1-W0-ep40/`
- `results/123450077/sprint2/summary.json`
- `results/123450077/sprint2/validation.json`

## 10. Reproduksibilitas eksperimen

### Eksperimen ablation

Seluruh eksperimen ablation menggunakan seed 1 dengan 20 epoch classifier.

```powershell
python models/123450077/run_sprint2.py --encoder E0 --weight W0 --seed 1 --epochs 20
python models/123450077/run_sprint2.py --encoder E1 --weight W0 --seed 1 --epochs 20
python models/123450077/run_sprint2.py --encoder E1 --weight W1 --seed 1 --epochs 20
```

### Konfigurasi akhir

Konfigurasi E1-W0-ep40 menggunakan 40 epoch classifier dengan tiga seed.

```powershell
python models/123450077/run_sprint2.py --encoder E1 --weight W0 --seed 1 --epochs 40
python models/123450077/run_sprint2.py --encoder E1 --weight W0 --seed 2 --epochs 40
python models/123450077/run_sprint2.py --encoder E1 --weight W0 --seed 3 --epochs 40
```

### Rekapitulasi dan validasi

```powershell
python models/123450077/summarize_sprint2.py
python models/123450077/validate_artifacts.py
```

Parameter `--epochs` memungkinkan seluruh eksperimen direproduksi tanpa mengubah kode secara manual. Seluruh eksperimen menggunakan dataset dan pembagian data yang sama tanpa memproses fitur maupun mengevaluasi data test.

## 11. Keterbatasan

- Dataset berasal dari satu sesi pengambilan data sehingga generalisasi terhadap ruangan dan kondisi lingkungan lain belum dapat disimpulkan.
- Distribusi kelas tidak seimbang, khususnya kelas 0.
- Ketiga seed menggunakan validation split yang sama sehingga standar deviasi hanya menggambarkan variasi akibat seed pelatihan.
- Ablation dilakukan menggunakan satu seed sehingga kesimpulannya terbatas pada konfigurasi dan seed yang diuji.
- Penambahan epoch berpotensi meningkatkan risiko overfitting.
- Performa AE masih berada di bawah baseline Random Forest.
- Evaluasi test belum dilakukan sesuai protokol Sprint 2.
- Data hash mengikuti MANIFEST dan evaluator yang berlaku saat eksperimen dilakukan. Perbedaan dengan hash yang tercantum pada backlog #24 masih menunggu konfirmasi.

## 12. Kesimpulan

Penyempurnaan Autoencoder melalui fine-tuning encoder tanpa class weight dan penambahan epoch classifier menjadi 40 berhasil meningkatkan performa validasi dibandingkan AE Sprint 1.

Konfigurasi akhir menghasilkan rata-rata Accuracy sebesar 78.70%, Macro F1 sebesar 82.53%, dan MAE sebesar 0.212963 pada tiga seed. Seluruh enam eksperimen telah melewati validasi artefak lokal dengan data hash yang konsisten dan tanpa evaluasi terhadap data test.