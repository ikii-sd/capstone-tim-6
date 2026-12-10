# Pembanding non-DL Sprint 2 — catatan Analis

Jalur: MFCC + Random Forest (`src/baseline/mfcc_rf.py`). Analis utama: David Boby C.
Nainggolan (122450048). Semua angka dari data primer sesi `tim06_sesi-20261113-200606`,
validasi 432 jendela (1 ulangan × 24 kondisi × 18 jendela), `data_hash`
`ffcb1966eec8bf6b285607a0e19e97c0` sama dengan MANIFEST tim. Data uji tidak disentuh.

## Hasil konfigurasi akhir

26 koefisien MFCC, mean+std (52 fitur), Random Forest 200 pohon, tanpa bobot kelas.

| Seed | val_acc | val_macro_f1 | val_mae | Jendela salah | Durasi |
|---|---|---|---|---|---|
| 1 | 0,990741 | 0,991224 | 0,009259 | 4/432 | 23,0 s |
| 2 | 0,967593 | 0,973189 | 0,032407 | 14/432 | 36,0 s |
| 3 | 0,953704 | 0,959462 | 0,046296 | 20/432 | 23,0 s |
| **Rerata ± sd** | **0,9707 ± 0,0187** | **0,9746 ± 0,0159** | **0,0293 ± 0,0187** | — | — |

`results/baseline/metrics.json` berisi seed 3. `src/baseline/validate_artifacts.py`
melaporkan `PASS`: metrik dihitung ulang dari `pred_val.npy` dan cocok, `data_hash` cocok
dengan MANIFEST, SHA-256 setiap CSV sesi cocok, dan tidak ada ulangan yang muncul di dua
bagian. Laporannya di `results/baseline/artifact_validation.json`.

Terhadap Sprint 1 (13 koefisien, 0,9105 ± 0,0013): **+0,0602 akurasi = 26 jendela dari
432**, yaitu 5,6× simpangan gabungan tiga seed. Ini perbaikan nyata, bukan derau.

## Ablation

Setiap varian memuat empat unsur yang diminta PROTOKOL §7.

### A1 — jumlah koefisien MFCC (ablation fitur, utama)

- **Komponen yang diubah:** `n_mfcc`, dari 13 menjadi 20, 26, dan 40.
- **Konfigurasi pembanding:** 13 koefisien mean+std, konfigurasi Sprint 1.
- **Alasan perubahan:** ablation P1 pada jalur CNN hari sebelumnya menunjukkan informasi
  pembeda jumlah alat berada di atas 1,5 kHz, dengan buzzer sebagai nada sempit. Tiga
  belas koefisien cepstral adalah ringkasan spektral yang terlalu kasar untuk menangkap
  nada sempit, jadi dugaannya menambah koefisien akan menolong.
- **Dampaknya**, tiga seed per titik:

| Koefisien | Fitur | val_acc | sd (jendela) | Jendela salah |
|---|---|---|---|---|
| 13 | 26 | 0,9105 ± 0,0013 | 0,6 | 39, 38, 39 |
| 20 | 40 | 0,9522 ± 0,0053 | 2,3 | 22, 22, 18 |
| **26** | **52** | **0,9707 ± 0,0187** | 8,1 | 4, 14, 20 |
| 40 | 80 | 0,9738 ± 0,0171 | 7,4 | 17, 3, 14 |

  Yang terpisah di luar derau hanya 26 lawan 13 (+26 jendela, 5,6× sd) dan 40 lawan 20
  (+9,3 jendela, 2,1× sd). **40 lawan 26 hanya +1,3 jendela, 0,2× sd — tidak terpisah.**
  Jadi kurvanya naik lalu mendatar di sekitar 26, bukan memuncak lalu turun.

- **Pilihan konfigurasi akhir:** 26 koefisien, karena seri dengan 40 tetapi memakai 28
  fitur lebih sedikit. Dipilih atas dasar kesederhanaan saat kinerja tidak terbedakan,
  bukan atas dasar angka tertinggi.

### A2 — bobot kelas

- **Komponen yang diubah:** `class_weight` Random Forest, dari `None` menjadi `'balanced'`.
- **Konfigurasi pembanding:** 13 koefisien mean+std, seed 1.
- **Alasan perubahan:** distribusi latih timpang, 252/1008/1260/504 jendela untuk kelas
  0–3, sehingga kelas 0 enam kali lebih jarang daripada kelas 2.
- **Dampaknya:** 0,914352 lawan 0,909722, yaitu +2 jendela pada satu seed, sementara
  simpangan antarseed konfigurasi itu 0,6 jendela. Perbaikannya kecil dan hanya diuji satu
  seed; tidak dipakai, karena ia tidak menyentuh kesalahan yang sebenarnya dominan
  (`2→3` dan `1→0`, bukan kesalahan pada kelas 0).

### A3 — mean saja, tanpa std

- **Komponen yang diubah:** ringkasan waktu, dari mean+std menjadi mean saja.
- **Konfigurasi pembanding:** 13 koefisien dan 26 koefisien, seed 1.
- **Alasan perubahan:** menguji apakah keragaman antarbingkai menyumbang, atau cukup nilai
  rata-ratanya. Kalau cukup mean, vektor fitur bisa separuh.
- **Dampaknya:** pada 13 koefisien, mean saja **lebih baik** (0,916667 lawan 0,909722);
  pada 26 koefisien, mean saja **lebih buruk** (0,983796 lawan 0,990741, satu seed).
  Arahnya berbalik, dan keduanya hanya satu seed, jadi tidak ada kesimpulan yang bisa
  ditegakkan. `std` dipertahankan karena konfigurasi akhir diuji tiga seed dengan `std`.

## Temuan: lebih banyak fitur membuat Random Forest tidak stabil

Simpangan baku antarseed naik tajam seiring jumlah fitur: 0,6 jendela pada 26 fitur,
2,3 pada 40 fitur, lalu 7–8 jendela pada 52 dan 80 fitur. Dengan hanya 3024 jendela latih,
keragaman bootstrap antarhutan menjadi terasa begitu ruang fitur melebar.

Akibat praktisnya: **angka satu seed pada konfigurasi berfitur banyak tidak boleh dipakai
untuk memilih apa pun.** Pada penyusunan catatan ini, pilihan 26 koefisien sempat diambil
dari satu seed yang kebetulan mencapai 0,9907; tiga seed menurunkannya ke 0,9707. Seluruh
angka di dokumen ini karena itu dilaporkan sebagai rerata ± simpangan baku tiga seed,
kecuali yang ditandai "satu seed".

## Perbandingan dengan jalur DL, dan status B-min

Pembandingnya harus setara. Jalur CNN memilih epoch dengan `val_acc` tertinggi lalu
melaporkan `val_acc` epoch itu juga, sehingga angkanya mengandung bias seleksi sebesar
+0,0077. Random Forest tidak punya epoch untuk dipilih, jadi angkanya bersih. Perbandingan
yang adil adalah terhadap CNN pada epoch terakhir:

| Jalur | val_acc | Catatan |
|---|---|---|
| CNN, epoch terpilih | 0,9985 ± 0,0013 | mengandung bias seleksi |
| CNN, epoch terakhir | 0,9908 ± 0,0061 | tanpa seleksi |
| MFCC + RF, 26 koefisien | 0,9707 ± 0,0187 | tanpa seleksi |

Selisihnya +0,0201 = 8,7 jendela, 1,8× simpangan gabungan. **Non-DL belum menyamai CNN.**

Karena itu usulan untuk kartu purwarupa: non-DL **tetap di tabel komparasi sebagai batas
bawah**, tetapi **belum memenuhi syarat B-min** yang berbunyi "sah bila 3-seed mendekati
CNN". Selisih 8,7 jendela dengan simpangan non-DL yang hampir tiga kali simpangan CNN
bukan "mendekati". Kalau tim tetap ingin inferensi tanpa ONNX, keputusan itu perlu diambil
secara sadar sebagai pertukaran akurasi, bukan atas dasar klaim kesetaraan.

Yang layak dicatat sebagai keunggulan non-DL: satu run 23–36 detik, tanpa torch, tanpa
ekspor model, dan vektor fiturnya 52 angka per jendela.

## Pola kesalahan

Konfigurasi akhir, tiga seed: seed 1 `{2→3: 3, 2→1: 1}`, seed 2 `{1→2: 8, 2→3: 6}`,
seed 3 `{1→2: 11, 2→3: 8, 1→0: 1}`. Arah dominannya **lebih hitung** (`1→2`, `2→3`),
berbeda dari konfigurasi Sprint 1 yang campuran (`2→3` dan `1→0` hampir seimbang).

Sebagai pembanding, ablation P1 pada jalur CNN — membuang pita di atas 1453 Hz —
menghasilkan 135 kesalahan **kurang hitung** berbanding 67 lebih hitung, karena buzzer
menjadi tak terlihat. Jadi kegagalan baseline di sini bukan kegagalan mendengar buzzer.

## Reproduksi

```
$py = "C:\Users\ASUS\AppData\Local\DSWorkbench\.venv-python-deep-learning\Scripts\python.exe"
& $py -m src.baseline.mfcc_rf --seed 1 --tag N0 --n-mfcc 13
& $py -m src.baseline.mfcc_rf --seed 1 --tag N1 --bobot-kelas
& $py -m src.baseline.mfcc_rf --seed 1 --tag N3 --tanpa-std
& $py -m src.baseline.mfcc_rf --seed 1 --tag N6 --n-mfcc 26 --tanpa-std
& $py -m src.baseline.mfcc_rf --seed 1 --tag N4 --n-mfcc 20
& $py -m src.baseline.mfcc_rf --seed 2 --tag N4s2 --n-mfcc 20
& $py -m src.baseline.mfcc_rf --seed 3 --tag N4s3 --n-mfcc 20
& $py -m src.baseline.mfcc_rf --seed 1 --tag N5 --n-mfcc 40
& $py -m src.baseline.mfcc_rf --seed 2 --tag N5s2 --n-mfcc 40
& $py -m src.baseline.mfcc_rf --seed 3 --tag N5s3 --n-mfcc 40
& $py -m src.baseline.mfcc_rf --seed 1
& $py -m src.baseline.mfcc_rf --seed 2
& $py -m src.baseline.mfcc_rf --seed 3
& $py -m src.baseline.validate_artifacts
```

Run ber-`--tag` menyimpan dan memulihkan `metrics.json` serta `pred_val.npy`, sehingga
artefak resmi tetap berisi konfigurasi akhir. Arsip tiap varian di
`results/baseline/ablation/<tag>.json` beserta `<tag>_pred_val.npy`. Konfigurasi akhir
dijalankan terakhir karena run tanpa `--tag` memang menimpa `metrics.json`.

Varian N2 (26 koefisien, seed 1) identik dengan konfigurasi akhir seed 1 dan dipertahankan
di arsip sebagai jejak urutan percobaan.

## Dua hal yang perlu ditindaklanjuti tim

**1. `requirements.txt` tidak pernah memuat dependensi baseline.** Berkas itu hanya berisi
`numpy`, `torch`, dan `torchvision`, padahal `src/baseline/mfcc_rf.py` memerlukan `librosa`
dan `scikit-learn`. Baseline karena itu tidak dapat dijalankan oleh siapa pun dengan
lingkungan bersih, sementara `run_all.py` diiklankan sebagai satu perintah reproduksi tim.
Keduanya sudah ditambahkan. Pemasangan `librosa 1.0.1` diperiksa dengan menjalankan ulang
konfigurasi Sprint 1 pada seed 2026 dan menghasilkan `0,912037 / 0,087963 / 0,895914`,
cocok persis dengan angka yang tersimpan di repo, jadi versi librosa tidak mengubah hasil
dan batas bawah longgar sudah memadai.

**2. `run_all.py` menjalankan baseline hanya satu seed.** Barisnya memanggil
`--seed a.seeds[0]`, sehingga `reports/hasil_komparasi.md` memuat satu seed non-DL dan
tidak dapat menampilkan rerata ± simpangan baku tiga seed yang diminta DoD. Angka tiga
seed ada di dokumen ini. Memperbaiki runner termasuk lingkup kartu integrasi #25, bukan
kartu ini, supaya batas kartu tetap jelas.

## Batasan

1. Validasi hanya 1 ulangan, 432 jendela. Pada konfigurasi berfitur banyak, simpangan
   antarseed mencapai 8 jendela, sehingga selisih di bawah sekitar 16 jendela sulit
   diputuskan dengan tiga seed.
2. Ablation A2 dan A3 masing-masing satu seed, sesuai DoD, sehingga keduanya petunjuk
   dan bukan kesimpulan. A1 dijalankan tiga seed per titik justru karena dipakai untuk
   memilih konfigurasi akhir.
3. `n_estimators` tetap 200 dan tidak pernah dicari. Menambah pohon adalah cara paling
   murah untuk menekan simpangan antarseed dan belum diuji.
4. Semua angka adalah validasi. Taksiran netral menunggu data uji pada sprint terakhir.
