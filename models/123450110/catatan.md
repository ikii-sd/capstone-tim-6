
# Catatan model 123450110

## Alasan optimizer

Optimizer yang digunakan adalah AdamW dengan learning rate 0.001 dan weight decay 0.01. AdamW dipilih karena menggabungkan adaptasi learning rate dengan regularisasi weight decay yang diterapkan secara terpisah dari pembaruan gradien. Konfigurasi ini dipertahankan agar eksperimen berfokus pada pengaruh komponen model dan pembobotan kelas.

## Regularisasi

Regularisasi dilakukan menggunakan dropout sebesar 0.1 pada Transformer Encoder dan sebelum classifier, serta weight decay sebesar 0.01 pada optimizer AdamW. Regularisasi ini digunakan untuk membantu mengurangi risiko overfitting pada proses pelatihan.

## Pencarian hyperparameter

| Parameter | Nilai |
|---|---:|
| Epoch | 2 |
| Batch size | 32 |
| Learning rate | 0.001 |
| Weight decay | 0.01 |
| Dropout | 0.1 |
| d_model | 64 |
| Attention heads | 4 |
| Encoder layers | 2 |
| Feedforward dimension | 256 |

Catatan: konfigurasi di atas merupakan konfigurasi yang digunakan dalam eksperimen. Pencarian beberapa kombinasi hyperparameter belum dilaporkan sebagai eksperimen terpisah.

## Ablation (>= 2)

Seluruh ablation menggunakan seed 1, fold 0, dan dataset yang sama.

| Eksperimen | Positional Embedding | Class Weighting | Accuracy | Macro-F1 | Durasi (detik) |
|---|---|---|---:|---:|---:|
| Baseline | ON | OFF | 0.949074 | 0.932296 | 109.42 |
| Ablation 1 | OFF | OFF | 0.951389 | 0.932071 | 33.19 |
| Ablation 2 | ON | ON | 0.960648 | 0.938281 | 31.73 |

Ablation pertama menunjukkan bahwa penghilangan positional embedding menghasilkan peningkatan accuracy yang kecil, tetapi macro-F1 mengalami penurunan tipis dibandingkan baseline.

Ablation kedua menunjukkan bahwa penggunaan class weighting menghasilkan peningkatan accuracy dan macro-F1 dibandingkan baseline. Berdasarkan hasil tersebut, class weighting dipilih untuk konfigurasi akhir.

## Hasil 3 seed konfigurasi akhir

Konfigurasi akhir menggunakan positional embedding ON dan class weighting ON. Eksperimen dilakukan menggunakan seed 1, 2, dan 3 pada fold 0 dengan data validasi.

| Seed | Accuracy | Macro-F1 | Durasi (detik) |
|---|---:|---:|---:|
| 1 | 0.960648 | 0.938281 | 31.08 |
| 2 | 0.865741 | 0.856469 | 30.73 |
| 3 | 0.949074 | 0.922330 | 30.34 |
| **Rata-rata** | **0.925154** | **0.905693** | **30.72** |

Hasil tiga seed menunjukkan adanya variasi performa antar-seed. Seed 1 menghasilkan performa tertinggi, sedangkan seed 2 menghasilkan performa terendah. Oleh karena itu, rata-rata tiga seed digunakan sebagai representasi performa konfigurasi akhir, bukan hanya mengambil hasil seed terbaik.

Evaluasi pada bagian ini menggunakan data validasi dan belum menggunakan data pengujian.
