# Capstone Deep Learning — starter tim

Template repositori tim untuk **Capstone Deep Learning: Satu Kasus, Lima Keluarga Model**
(Program Studi Sains Data ITERA, Data Science Workbench). Satu tim = satu repositori yang
dibuat dari template ini; setiap anggota memiliki satu keluarga model dan satu folder.

**Kasus dan dataset tiap tim berbeda.** Keduanya ditetapkan tim pengajar (dosen pengampu bersama
pembimbing) dan tercatat di kartu *Kasus tim* pada Papan Tim Workbench beserta tautan
datasetnya. Starter ini tidak memuat dataset apa pun; yang dibakukan adalah **cara
mengevaluasi dan melaporkan**, sehingga lima model tim dibandingkan secara adil dan hasilnya
dapat direproduksi.

## Struktur

```text
src/common/        milik starter — jangan diubah: evaluate (penilai), split (split beku), manifest (data_hash), baseline
src/protokol/      milik tim, DIBEKUKAN setelah Sprint 0 dengan persetujuan pembimbing: data.py (pemuat kasus tim), PROTOKOL.md
data/              dataset kasus tim (tidak di-commit; lihat data/MANIFEST.json)
models/<nim>/      milik satu anggota — kode model, run.py
results/<nim>/     berkas hasil anggota: pred_val.npy, pred_test.npy, metrics.json
reports/individu/<nim>.md   laporan perorangan (≤ 1200 kata)
reports/tim.md     laporan tim (6 bagian)
AI_LOG.md          catatan pemakaian AI tim
run_all.py         satu perintah: jalankan semua model dan rakit tabel komparasi
```

## Sprint 0: membekukan protokol tim

Penjaga Data \& Evaluasi mengerjakan ini bersama tim, lalu meminta persetujuan pembimbing
lewat *pull request* ke `main`:

1. Unduh dataset dari tautan di kartu *Kasus tim* ke `data/` (folder ini tidak di-commit).
   Isi `data/MANIFEST.json` dengan tautan sumber dan daftar berkas; `src.common.manifest`
   menghitung `data_hash` dari isi berkas itu, sehingga semua anggota memakai data yang sama.
2. Isi `src/protokol/data.py`: fungsi `muat()` mengembalikan `X_train, y_train, X_val, y_val,
   X_test, y_test` memakai split beku dari `src.common.split` (seed 2026). Contoh lengkap
   untuk Fashion-MNIST ada di `src/protokol/contoh_fashion_mnist.py`.
3. Tulis `src/protokol/PROTOKOL.md`: jenis tugas (`klasifikasi` atau `regresi`), metrik utama,
   ukuran split, anggaran komputasi, dan aturan evaluasi data uji (sekali, di sprint terakhir).
4. Jalankan baseline untuk memastikan jalur evaluasi hidup:

   ```bash
   pip install -r requirements.txt
   python -m src.common.baseline --seed 2026
   ```

   Hasilnya di `results/baseline/metrics.json`: batas bawah yang harus dilampaui setiap model.

Setelah *pull request* protokol digabung, `src/protokol/` tidak diubah lagi sampai akhir;
perubahan hanya lewat *pull request* yang disetujui pembimbing.

## Sprint 1 dan seterusnya: model tiap anggota

1. Salin `models/TEMPLATE/` menjadi `models/<nim>/`, isi `run.py` sesuai `models/README.md`.
2. Jalankan tiga seed pada konfigurasi akhir:

   ```bash
   python models/<nim>/run.py --seed 1 && python models/<nim>/run.py --seed 2 && python models/<nim>/run.py --seed 3
   ```

   Setiap run menulis `results/<nim>/metrics.json` lewat `src.common.evaluate`; Local Runner
   memeriksanya (skema `metrik/seed/data_hash`, isi sama dengan HEAD) saat *Periksa artefak*
   ditekan di aplikasi DSWorkbench.
3. Perintah reproduksi tim (dinilai pada sprint terakhir): `python run_all.py`.

## Yang dibakukan untuk semua tim

- Split latih/validasi beku dari data latih dengan seed 2026 (`src/common/split.py`); data uji
  hanya dievaluasi **sekali** oleh Penjaga Data pada sprint terakhir (`--final`).
- Metrik: klasifikasi → akurasi dan macro-F1; regresi → RMSE, MAE, R². Metrik utama ditulis di
  `PROTOKOL.md`. Hasil konfigurasi akhir dilaporkan sebagai rerata ± simpangan baku dari 3 seed.
- Anggaran komputasi ≤ 20 menit pelatihan per run di CPU laptop (atau sesuai yang disetujui
  pembimbing untuk kasus tim); catat `--durasi` dan `--perangkat`.
- `data_hash` dihitung dari berkas di `data/MANIFEST.json` dan split; jangan diisi manual.

## Jalur model

| Jalur | Keluarga | Modul |
|---|---|---|
| `cnn` | CNN (1D/2D sesuai data) | 05 |
| `tl` | Transfer learning / fine-tuning model pralatih | 06 |
| `rnn` | RNN → LSTM/GRU | 07–08 |
| `trf` | Transformer encoder | 09 |
| `ae` | Autoencoder → representasi untuk klasifikasi/regresi/anomali | — |

Pembimbing boleh menyesuaikan pilihan jalur dengan sifat data kasus tim. Syarat semua model:
optimizer dengan alasan tertulis, ≥ 1 regularisasi, tuning hyperparameter dengan catatan
pencarian, ≥ 2 ablation, 3 seed pada konfigurasi akhir.

Lisensi: MIT. Repo ini masuk Galeri Capstone sebagai portofolio setelah semester berakhir.

## Reproduksi Demo Sprint 1 — Tim 6

### Tujuan

Tim 6 mengembangkan model deep learning untuk mengklasifikasikan
jumlah perangkat bersuara yang aktif (kelas 0, 1, 2, atau 3)
berdasarkan rekaman audio meja.

Model yang ditampilkan: CNN, Transfer Learning, Autoencoder,
dan Transformer.

### Persiapan lingkungan dan dataset

Instal dependensi dari akar repository:

```bash
pip install -r requirements.txt
```

Dataset audio primer tidak disimpan langsung di GitHub.
Siapkan folder sesi rekaman pada komputer masing-masing,
kemudian atur variabel lingkungan `SESI` sesuai lokasi dataset.

Contoh untuk Git Bash di Windows:

```bash
export SESI="D:/Downloads/tim06_sesi-20261113-200606/sesi-20261113-200606"
export PYTHONIOENCODING=utf-8
```

Path di atas merupakan contoh dari laptop Ihsan dan harus diganti
sesuai lokasi dataset pada komputer pengguna.

### Menjalankan Transformer (sudah diuji)

Dari direktori akar repository:

```bash
python run_all.py --seeds 1 --hanya 123450110 --tanpa-baseline
```

Perintah tersebut menjalankan jalur Transformer dengan seed 1,
memanggil evaluator resmi, dan memperbarui tabel komparasi.

Hasil evaluasi Transformer tersedia di:

- `results/123450110/metrics.json`
- `results/123450110/fold_0/pred_val.npy`
- `reports/hasil_komparasi.md`

### Jalur model Tim 6

| Model | NIM |
|---|---|
| CNN | 122450048 |
| Transfer Learning | 122450138 |
| Autoencoder | 123450077 |
| Transformer | 123450110 |

Perintah reproduksi seluruh model dari README starter adalah:

```bash
python run_all.py
```

Perintah tersebut adalah jalur integrasi tim dan belum dinyatakan
berhasil secara menyeluruh dalam pengujian Demo Sprint 1 ini.
Pengujian terbaru yang terkonfirmasi berhasil adalah jalur
Transformer dengan seed 1.

### Evaluasi dan tabel komparasi

Evaluator resmi menuliskan Accuracy dan Macro-F1 validasi
ke `results/<nim>/metrics.json`.

Hash dataset pada artefak validasi CNN, Transfer Learning, Autoencoder,
Transformer, dan baseline MFCC + Random Forest sudah sama:

`ffcb1966eec8bf6b285607a0e19e97c0`

Artefak CNN terbaru di `results/122450048/metrics.json` menggunakan seed 3,
Accuracy 0,997685 dan Macro-F1 0,998439. Seluruh artefak tersebut memuat
432 sampel validasi dan belum mengevaluasi data uji.

Lihat [tabel komparasi Demo Sprint 1](reports/hasil_komparasi.md) untuk hasil
keempat model dan baseline beserta seed, durasi, perangkat, dan tautan sumber.
Tabel utama merupakan snapshot artefak tersimpan per model, bukan rerata tiga seed
atau bukti bahwa semua model berhasil dijalankan ulang sekaligus.

Perintah `run_all.py` menulis ulang tabel komparasi. Jika memakai `--hanya`,
tabel keluaran hanya mencakup model yang dijalankan serta baseline tersimpan;
menjalankan Transformer saja dapat mengganti tabel lengkap dengan tabel parsial.

Data uji tidak dievaluasi pada demo ini. Opsi `--final`
hanya digunakan pada sprint terakhir sesuai protokol.

### Purwarupa inferensi B-min — kandidat CNN B0

Sebagai bagian dari Backlog #26, dilakukan ekspor CNN B0 ke ONNX dan pengukuran inferensi menggunakan ONNX Runtime pada CPU. CNN B0 saat ini diperlakukan sebagai kandidat purwarupa sementara sambil menunggu hasil pembanding Backlog #25.

**Hasil pengukuran kandidat:**

| Komponen | Hasil |
|---|---:|
| Sampel validasi | 432 |
| Accuracy validasi | 0.997685 |
| Prediksi ONNX identik dengan PyTorch | 432 dari 432 |
| Ukuran total artefak ONNX | 98.08 KB |
| Latensi model saja (median) | 0.2149 ms |
| Latensi model saja (p95) | 0.3122 ms |
| Latensi end-to-end (median) | 2.2609 ms |
| Latensi end-to-end (p95) | 3.4448 ms |

Pengukuran end-to-end mencakup ekstraksi fitur log-mel, normalisasi, dan inferensi ONNX untuk satu jendela audio berdurasi 2 detik. Pembacaan audio dari disk tidak termasuk dalam pengukuran. Latensi dihitung dari 100 pengulangan setelah 10 kali pemanasan.

**Contoh inferensi dari data validasi:**

| Ulangan | Kondisi | Label sebenarnya | Prediksi ONNX | Hasil |
|---:|---|---:|---:|---|
| 1 | k255-p200-b0-l0 | 2 | 1 | Salah |
| 1 | k0-p0-b0-l255 | 0 | 0 | Benar |
| 1 | k128-p0-b0-l255 | 1 | 1 | Benar |
| 1 | k255-p0-b1-l0 | 2 | 2 | Benar |
| 1 | k128-p200-b1-l0 | 3 | 3 | Benar |

Prediksi ONNX identik dengan prediksi PyTorch pada seluruh 432 sampel validasi. Tidak ada data uji yang digunakan dalam pengukuran ini.

Artefak dan hasil pengukuran tersimpan di `models/123450110/bmin/`, meliputi `cnn_b0.onnx`, `cnn_b0.onnx.data`, `benchmark_results.json`, dan `validation_examples.json`.

Pemilihan CNN B0 sebagai jalur final belum ditetapkan. Keputusan akhir menunggu pembanding Backlog #25 dengan mempertimbangkan performa validasi, ukuran artefak, dan latensi inferensi.

### Purwarupa inferensi B-min — kandidat CNN B0

Sebagai bagian dari Backlog #26, dilakukan ekspor CNN B0 ke ONNX dan pengukuran inferensi menggunakan ONNX Runtime pada CPU. CNN B0 saat ini diperlakukan sebagai kandidat purwarupa sementara sambil menunggu hasil pembanding Backlog #25.

**Hasil pengukuran kandidat:**

| Komponen | Hasil |
|---|---:|
| Sampel validasi | 432 |
| Accuracy validasi | 0.997685 |
| Prediksi ONNX identik dengan PyTorch | 432 dari 432 |
| Ukuran total artefak ONNX | 98.08 KB |
| Latensi model saja (median) | 0.2149 ms |
| Latensi model saja (p95) | 0.3122 ms |
| Latensi end-to-end (median) | 2.2609 ms |
| Latensi end-to-end (p95) | 3.4448 ms |

Pengukuran end-to-end mencakup ekstraksi fitur log-mel, normalisasi, dan inferensi ONNX untuk satu jendela audio berdurasi 2 detik. Pembacaan audio dari disk tidak termasuk dalam pengukuran. Latensi dihitung dari 100 pengulangan setelah 10 kali pemanasan.

**Contoh inferensi dari data validasi:**

| Ulangan | Kondisi | Label sebenarnya | Prediksi ONNX | Hasil |
|---:|---|---:|---:|---|
| 1 | k255-p200-b0-l0 | 2 | 1 | Salah |
| 1 | k0-p0-b0-l255 | 0 | 0 | Benar |
| 1 | k128-p0-b0-l255 | 1 | 1 | Benar |
| 1 | k255-p0-b1-l0 | 2 | 2 | Benar |
| 1 | k128-p200-b1-l0 | 3 | 3 | Benar |

Prediksi ONNX identik dengan prediksi PyTorch pada seluruh 432 sampel validasi. Tidak ada data uji yang digunakan dalam pengukuran ini.

Artefak dan hasil pengukuran tersimpan di `models/123450110/bmin/`, meliputi `cnn_b0.onnx`, `cnn_b0.onnx.data`, `benchmark_results.json`, dan `validation_examples.json`.

Pemilihan CNN B0 sebagai jalur final belum ditetapkan. Keputusan akhir menunggu pembanding Backlog #25 dengan mempertimbangkan performa validasi, ukuran artefak, dan latensi inferensi.