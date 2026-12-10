# Menghitung jumlah alat bersuara dari audio meja — Capstone Deep Learning Tim 6

Program Studi Sains Data, Institut Teknologi Sumatera. Kasus t06.

Satu jendela audio berdurasi 2 detik masuk, satu bilangan 0–3 keluar: **berapa alat yang
sedang bersuara**. Meja percobaan memuat empat perangkat — kipas, pompa, buzzer, dan lampu
— tetapi lampu tidak mengeluarkan suara dan sengaja dipasang sebagai pengecoh. Model yang
benar harus mengabaikannya.

## Pertanyaan yang dijawab

1. Dapatkah jumlah alat bersuara ditaksir dari audio saja, tanpa sensor lain?
2. Seberapa jauh jalur deep learning mengungguli pembanding non-DL pada data yang sama?
3. Apakah model memakai suara, atau diam-diam memanfaatkan korelasi lain? Lampu yang bisu
   adalah uji kebocoran itu.
4. Pada kondisi mana model gagal, dan apa penyebabnya secara akustik?

## Data

Satu sesi meja, `sesi-20261113-200606`. Rekaman audio 16 kHz tersimpan sebagai 106 potongan
WAV berurutan yang diiris menurut garis waktu `t_mulai_host` di `audio_index.csv`.

| Besaran | Nilai |
|---|---|
| Kondisi | 24 (kipas 0/128/255 × pompa 0/200 × buzzer 0/1 × lampu 0/255) |
| Ulangan | 12 |
| Rekaman | 288, masing-masing 20 detik |
| `data_hash` | `ffcb1966eec8bf6b285607a0e19e97c0` |
| Parameter split | `split:2026` |

Label adalah jumlah alat bersuara: `kipas > 0` ditambah `pompa > 0` ditambah `buzzer == 1`.
Lampu tidak pernah dihitung.

Data mentah **tidak** disertakan dalam repositori ini; lihat *Cara menjalankan ulang*.

## Protokol

Dibekukan bersama pada Sprint 0 dan tidak berubah sejak itu. Rinciannya di
[`src/protokol/PROTOKOL.md`](src/protokol/PROTOKOL.md), kodenya di
[`src/protokol/data.py`](src/protokol/data.py).

Satu detik pertama tiap kondisi dibuang karena memuat transisi penyalaan. Sisanya dipotong
menjadi jendela 2 detik dengan geseran 1 detik, menghasilkan 18 jendela per kondisi. Fitur
berupa log-mel 64 pita, FFT 1024, hop 320 (20 ms), rentang 0–8000 Hz, sehingga tiap jendela
berbentuk `(64, 101)`. Normalisasi per pita dihitung **hanya dari data latih**.

Satuan pemisahan adalah **ulangan**, bukan jendela, sehingga tidak ada kondisi yang sama
muncul di dua bagian sekaligus. Pada lipatan 0:

| Bagian | Ulangan | Jendela |
|---|---|---|
| Latih | 3, 4, 5, 6, 8, 11, 12 | 3024 |
| Validasi | 1 | 432 |
| Uji | 2, 7, 9, 10 | 1728 |

**Data uji belum dibuka pada Sprint 2.** Seluruh angka di bawah adalah validasi. Opsi
`--final` hanya dijalankan sekali pada sprint terakhir, oleh Penjaga Data.

## Jalur yang dibandingkan

| Jalur | Berkas | Penanggung jawab |
|---|---|---|
| CNN 2D | [`models/122450048/run.py`](models/122450048/run.py) | David Boby C. Nainggolan |
| Transfer Learning (PANNs Cnn6) | [`models/122450138/run.py`](models/122450138/run.py) | Ahmad Rizqi |
| Autoencoder + classifier | [`models/123450077/run.py`](models/123450077/run.py) | Wan Nashwa Alhasni Yuska |
| Transformer encoder | [`models/123450110/run.py`](models/123450110/run.py) | Ihsan Maulana Yusuf |
| Pembanding non-DL: MFCC + Random Forest | [`src/baseline/mfcc_rf.py`](src/baseline/mfcc_rf.py) | David Boby C. Nainggolan |

### Tabel komparasi tiga seed

Dihasilkan `python run_all.py --seeds 1 2 3` dari klon bersih, 10 Desember 2026, CPU laptop Windows 11, lama jalan 1 jam 51 menit, `data_hash` `ffcb1966eec8bf6b285607a0e19e97c0`.

| Jalur | Model | Seed | val_acc | val_macro_f1 | test_acc | durasi (s) | perangkat |
|---|---|---|---|---|---|---|---|
| baseline | mfcc_mean_std_random_forest | 1, 2, 3 | 0.9707 ± 0.0187 | 0.9746 ± 0.0159 | — | 44.8 ± 15.1 | cpu laptop |
| 122450048 | cnn | 1, 2, 3 | 0.9985 ± 0.0013 | 0.9987 ± 0.0012 | — | 379.5 ± 13.6 | cpu laptop |
| 122450138 | tl | 1, 2, 3 | 0.9367 ± 0.0171 | 0.9434 ± 0.0120 | — | 1544.0 ± 327.4 | cpu laptop |
| 123450077 | ae | 1, 2, 3 | 0.7870 ± 0.0228 | 0.8253 ± 0.0288 | — | 243.2 ± 7.5 | cpu laptop |
| 123450110 | trf | 1, 2, 3 | 0.9252 ± 0.0518 | 0.9057 ± 0.0434 | — | 106.4 ± 3.4 | cpu laptop |

Tabel lengkap beserta nilai tiap seed ada di
[`reports/hasil_komparasi.md`](reports/hasil_komparasi.md), dibangkitkan oleh `run_all.py`.

Dua hal yang perlu dibaca bersama angka-angka itu. Pertama, jalur CNN memilih epoch dengan
`val_acc` tertinggi lalu melaporkan `val_acc` epoch tersebut, sehingga angkanya mengandung
bias seleksi sebesar +0,0077 akurasi (3,3 jendela dari 432); angka yang setara dengan jalur
lain adalah 0,9908 ± 0,0061 pada epoch terakhir. Kedua, validasi hanya berisi 432 jendela,
sehingga selisih di bawah sekitar 3 jendela tidak dapat dibedakan dari derau antarseed.

## Purwarupa B-min

Jalur terpilih: **CNN**, diekspor ke ONNX. Dipilih bukan karena metriknya tertinggi saja,
melainkan karena unggul pada kedua sumbu sekaligus: akurasi tertinggi **dan** artefak
terkecil serta latensi terendah. Pembanding non-DL menarik karena tidak memerlukan ONNX
maupun PyTorch di mesin inferensi, tetapi tiga seed menempatkannya pada 0,9707 ± 0,0187
berbanding 0,9908 ± 0,0061 milik CNN — selisih 8,7 jendela dari 432, sehingga syarat
"mendekati CNN" tidak terpenuhi.

| Komponen | Hasil |
|---|---:|
| Ukuran artefak ONNX | 98,08 KB |
| Latensi model saja (median) | 0,2149 ms |
| Latensi model saja (p95) | 0,3122 ms |
| Latensi end-to-end (median) | 2,2609 ms |
| Latensi end-to-end (p95) | 3,4448 ms |
| Prediksi ONNX identik dengan PyTorch | 432 dari 432 |

Pengukuran end-to-end mencakup ekstraksi log-mel, normalisasi, dan inferensi untuk satu
jendela 2 detik di CPU laptop; pembacaan audio dari disk tidak termasuk. Angka diambil dari
100 pengulangan setelah 10 kali pemanasan.

### Contoh inferensi pada data validasi

| Ulangan | Kondisi | Label | Prediksi ONNX | Hasil |
|---:|---|---:|---:|---|
| 1 | `k0-p0-b0-l255` | 0 | 0 | Benar |
| 1 | `k128-p0-b0-l255` | 1 | 1 | Benar |
| 1 | `k255-p0-b1-l0` | 2 | 2 | Benar |
| 1 | `k128-p200-b1-l0` | 3 | 3 | Benar |
| 1 | `k255-p200-b0-l0` | 2 | 1 | Salah |

Baris pertama adalah kondisi hening dengan lampu menyala terang: model tidak terpancing
menghitung alat bisu. Baris terakhir adalah satu-satunya kesalahan pada seluruh 432 jendela
validasi, dan terjadi saat kipas pada kecepatan penuh menutupi pompa. Tidak ada data uji
yang dipakai di sini.

Artefak tersimpan di `models/123450110/bmin/`: `cnn_b0.onnx`, `benchmark_results.json`, dan
`validation_examples.json`.

## Batas berlaku

Hasil di atas berlaku untuk satu sesi meja, satu ruangan, dan satu set perangkat fisik.
Yang perlu diketahui sebelum menggeneralisasi:

1. **Validasi hanya satu ulangan**, 432 jendela. Satu jendela bernilai 0,0023 akurasi.
2. **Tugas hampir saturasi** pada jalur terbaik, sehingga sebagian besar perbandingan
   antarkonfigurasi tidak dapat dipisahkan dari derau.
3. **Pita tinggi menentukan.** Membatasi masukan ke pita mel di bawah 1453 Hz menjatuhkan
   akurasi CNN dari 0,9954 ke 0,3889, dengan kesalahan terkonsentrasi pada kondisi
   ber-buzzer. Energi buzzer berada di atas 1,5 kHz, dan tanpa pita itu buzzer menjadi
   tak terlihat.
4. **Kipas pada kecepatan penuh adalah kasus tersulit**, bukan kipas pelan. Kelompok
   kipas 128 bersama buzzer justru sempurna pada konfigurasi akhir.
5. **Lampu tidak pernah menyebabkan kesalahan** pada konfigurasi akhir, jadi tidak ada
   tanda kebocoran non-akustik.
6. 763 sampel (47,7 ms dari 5760 detik) diisi interpolasi linear pada batas potongan WAV.

## Cara menjalankan ulang

Diuji dari klon bersih di Windows 11, Python dari lingkungan `.venv-python-deep-learning`.

```bash
git clone https://github.com/ikii-sd/capstone-tim-6.git
cd capstone-tim-6
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Siapkan data satu kali. Arsip sesi diambil dari kartu **Data meja** pada papan tim dan
tidak disertakan di repositori:

```bash
mkdir -p data/sesi-20261113-200606
# ekstrak arsip sesi-20261113-200606 ke folder tersebut
# salin juga tujuh berkas CSV sesi ke data/ sesuai daftar di data/MANIFEST.json
```

Pastikan hash datanya cocok sebelum melanjutkan:

```bash
python -c "from src.common import manifest, split; print(manifest.data_hash(f'split:{split.SEED_SPLIT}'.encode()))"
# harus mencetak ffcb1966eec8bf6b285607a0e19e97c0
```

Lalu:

```bash
python -m pytest -q
python run_all.py --seeds 1 2 3
```

Perintah terakhir menjalankan pembanding non-DL dan keempat jalur untuk tiga seed, lalu
menulis [`reports/hasil_komparasi.md`](reports/hasil_komparasi.md).

> Dua perintah yang tercantum pada kartu pembimbing, `python -m src.protokol.mutu` dan
> `python -m src.protokol.analisis`, belum tersedia di repositori ini dan sedang
> dikonfirmasi. Keduanya tidak diperlukan untuk menghasilkan tabel komparasi.

## Tim

| Nama | NIM | Jalur dan peran |
|---|---|---|
| David Boby C. Nainggolan | 122450048 | CNN, Penjaga Data, pembanding non-DL, integrasi |
| Ahmad Rizqi | 122450138 | Transfer Learning, koordinasi dan laporan |
| Wan Nashwa Alhasni Yuska | 123450077 | Autoencoder, protokol |
| Ihsan Maulana Yusuf | 123450110 | Transformer, purwarupa B-min |

## Dokumen lain

- [Laporan tim](reports/tim.md) — ringkasan lintas jalur dan pembagian kerja
- [Catatan penggunaan AI](AI_LOG.md)
- [Protokol data](src/protokol/PROTOKOL.md)
- Catatan tiap jalur: `models/<nim>/catatan.md`
- Catatan pembanding non-DL: [`reports/baseline/SPRINT-2-NONDL.md`](reports/baseline/SPRINT-2-NONDL.md)
