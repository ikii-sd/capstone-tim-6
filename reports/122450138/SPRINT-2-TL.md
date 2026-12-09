# T-20 — Transfer Learning Sprint 2

PANNs Cnn6 memakai bobot AudioSet, masukan Log-Mel 64 × 101, dan klasifikasi
jumlah alat 0–3. Acuan membekukan bn0 dan tiga blok pertama, lalu melatih blok
keempat, fc1, dan classifier. AdamW memisahkan weight decay dari pembaruan
gradien. Dropout 0,3 dan weight decay 0,01 memberi regularisasi selama
fine-tuning. Batch 64 dan 25 epoch dipertahankan dalam pengujian learning rate.

Percobaan memakai audio meja, fold 0 (split seed 2026), 3.024 jendela latih
dan 432 validasi. Pemilihan checkpoint memakai Accuracy validasi tertinggi.
Data uji tidak dievaluasi. Hash evaluator dihitung ulang dari tujuh CSV dan
split, yaitu `ffcb1966eec8bf6b285607a0e19e97c0`. Ini sesuai artefak dan hash
sementara #24. Pemeriksaan terpisah terhadap manifest sesi mengonfirmasi
ukuran dan SHA-256 seluruh 106 WAV lokal. Satu entri non-WAV, log.txt, berbeda.

## Konfigurasi acuan dan ablasi

Arsip eksperimen dari 25 November dihitung ulang terhadap label validasi lokal.
Setiap baris adalah rata-rata ± simpangan baku sampel dari seed 1, 2, 3.

| Konfigurasi | Accuracy | MAE | Macro-F1 |
|---|---:|---:|---:|
| [Partial fine-tuning, LR 0,001](../../results/122450138/experiments/957ac563eaef) | 0.948302 ± 0.012749 | 0.051698 ± 0.012749 | 0.948312 ± 0.012376 |
| [Ablasi A: backbone beku penuh, embedding dinormalisasi](../../results/122450138/experiments/677cdbb32828) | 0.850309 ± 0.004819 | 0.155864 ± 0.007441 | 0.865085 ± 0.002286 |
| [Ablasi B: tanpa dropout dan weight decay](../../results/122450138/experiments/fd414f8494f2) | 0.941358 ± 0.011419 | 0.060185 ± 0.014080 | 0.941157 ± 0.009808 |

Ablasi A menguji mode ekstraktor beku bawaan. Mode tersebut juga menormalisasi
embedding sehingga efek pembekuan sendiri tidak terisolasi. Ablasi B menguji
dua regularisasi secara bersamaan. Keduanya menghasilkan MAE lebih tinggi
daripada konfigurasi acuan pada rata-rata tiga seed.

## Tuning Sprint 2

Percobaan baru menurunkan learning rate menjadi 0,0005. Konfigurasi lain sama
dengan partial fine-tuning acuan. Semua run menggunakan NVIDIA GeForce GTX 1650.

| Seed | Accuracy | MAE | Macro-F1 |
|---|---:|---:|---:|
| 1 | 0.946759 | 0.053241 | 0.950631 |
| 2 | 0.921296 | 0.078704 | 0.934217 |
| 3 | 0.925926 | 0.074074 | 0.939646 |
| Rata-rata ± simpangan baku | 0.931327 ± 0.013564 | 0.068673 ± 0.013564 | 0.941498 ± 0.008362 |

Konfigurasi akhir tetap **partial fine-tuning dengan LR 0,001**.
Penurunan learning rate tidak memberikan peningkatan serentak pada
Accuracy dan MAE rata-rata. Hasil akhir yang dipertahankan berasal
dari tiga seed acuan dan diverifikasi ulang pada data lokal.

[Arsip percobaan baru](../../results/122450138/experiments/b815fc93505b) dan [hasil pemeriksaan 12 run](../../results/122450138/sprint2_validation.json) mencatat bukti per seed.

## Reproduksi

Siapkan dependensi dan folder sesi primer lokal sesuai README, serta tujuh
CSV manifest di `data/`. Pada Windows PowerShell gunakan `$env:SESI` untuk
menunjuk folder sesi. Bobot PANNs diambil dari Zenodo atau cache Torch.
Perintah berikut menghasilkan metrics.json, prediksi, dan konfigurasi per seed.
Setiap run juga menimpa artefak utama di folder NIM.

```powershell
foreach ($seed in 2,3,1) {
    python models/122450138/run.py --seed $seed --lr 0.0005
    if ($LASTEXITCODE -ne 0) { throw "Run learning rate gagal" }
    python models/122450138/run.py --seed $seed --freeze-blocks 4
    if ($LASTEXITCODE -ne 0) { throw "Ablasi A gagal" }
    python models/122450138/run.py --seed $seed --dropout 0 --wd 0
    if ($LASTEXITCODE -ne 0) { throw "Ablasi B gagal" }
    python models/122450138/run.py --seed $seed
    if ($LASTEXITCODE -ne 0) { throw "Run acuan gagal" }
}
```
