# Catatan jalur CNN — 122450048

Kasus t06: menghitung jumlah alat bersuara (0–3) dari audio 16 kHz. Masukan log-mel
`(64, 101)` dari protokol beku `src/protokol/data.py`. Semua angka di bawah berasal dari
data primer sesi `tim06_sesi-20261113-200606`; tidak ada hasil dari data sintetis.

## Cara membaca angka di dokumen ini

`run.py` memilih epoch dengan `val_acc` tertinggi (early stopping), lalu epoch itulah
yang dipakai untuk prediksi. Akibatnya `val_acc` yang ditulis `metrics.json` adalah
**maksimum atas 12 kali melihat data validasi** — skor yang dipakai untuk memilih, bukan
taksiran netral. Pada konfigurasi akhir biasnya terukur:

| Pelaporan | 3 seed |
|---|---|
| Epoch terpilih (maksimum val) — isi `metrics.json` | 0,9985 ± 0,0013 |
| Epoch terakhir (tanpa seleksi) | 0,9908 ± 0,0061 |
| Bias seleksi | +0,0077 akurasi = 3,3 jendela dari 432 |

Karena itu setiap perbandingan di bawah dilaporkan pada **epoch terakhir**, dan simpangan
baku pembandingnya adalah 0,0061 (2,7 jendela) dari tiga seed konfigurasi akhir. Selisih
di bawah sekitar 3 jendela tidak dapat dibedakan dari derau. Taksiran yang netral hanya
bisa datang dari data uji, yang belum pernah disentuh dan menurut PROTOKOL §8 baru dibuka
sekali pada sprint terakhir.

Validasi berisi 432 jendela (1 ulangan × 24 kondisi × 18 jendela), jadi satu jendela
bernilai 0,0023 akurasi. Varian ablation dijalankan satu seed, sesuai DoD Sprint 2.

## Alasan optimizer

AdamW, `lr 1e-3`, `weight_decay 1e-4`, `batch 64`, 12 epoch.

AdamW dipilih karena laju belajar per parameter membuat tiga blok konvolusi konvergen
tanpa penjadwalan laju, yang penting di bawah anggaran 20 menit per run di CPU laptop:
tidak ada waktu untuk mencari jadwal laju. `weight_decay` dipisahkan dari gradien (AdamW,
bukan Adam dengan L2) supaya penyusutan bobot tidak ikut diskalakan momen adaptif.

Laju 1e-3 diuji terhadap dua pembanding (H1, H2 di bawah): 3e-3 terukur lebih buruk
(−6 jendela), 3e-4 setara tetapi loss akhirnya tiga kali lebih tinggi (0,0982 lawan
0,0284), artinya belum konvergen dalam 12 epoch. Jadi 1e-3 bukan nilai bawaan yang
dibiarkan, melainkan yang bertahan terhadap kedua arah.

## Regularisasi

Dua, dan hanya satu yang bisa ditunjukkan berguna.

**BatchNorm sesudah tiap konvolusi — terbukti berguna.** Tanpa BatchNorm (H4) akurasi
epoch terakhir jatuh dari 0,9954 ke 0,9444, yaitu 22 jendela, jauh di luar derau 2,7
jendela. Perannya terlihat juga pada kecepatan konvergensi: epoch 1 mencapai `val_acc`
0,9861 dengan BatchNorm lawan 0,7014 tanpa. Di bawah anggaran 12 epoch itu menentukan.

Catatan penting: pada metrik epoch terpilih, H4 justru tampak **sempurna** (1,0), karena
sempat menyentuh 1,0 di epoch 11 lalu jatuh ke 0,9444 di epoch 12. Kegunaan BatchNorm
hanya terlihat setelah bias seleksi dibuka. Ini contoh konkret mengapa dokumen ini
melaporkan epoch terakhir.

**Dropout 0,3 sebelum lapisan linear — tidak terukur.** Dengan `dropout 0` (H3) akurasi
epoch terakhir sama persis, 0,9954. Jadi tidak ada bukti dropout menolong pada data ini.
Dropout tetap dipertahankan karena data latih hanya 3024 jendela dari 8 ulangan dan data
uji belum pernah dilihat; biayanya nol dan ia asuransi terhadap selisih distribusi yang
belum terukur. Kalau pembimbing lebih suka model paling sederhana yang didukung bukti,
`dropout 0` sama sahnya dan saya siap mengubahnya.

`AdaptiveAvgPool2d((4, 1))` juga meredam kapasitas dengan merata-ratakan seluruh sumbu
waktu dan menyisakan empat zona frekuensi, tetapi itu pilihan arsitektur, bukan
regularisasi yang diablasi di sini.

## Pencarian hyperparameter (tabel)

Satu seed (1), semuanya ber-`--tag` sehingga tidak menimpa artefak resmi. Pembanding B0
adalah konfigurasi akhir.

| Tag | Ubahan dari B0 | val_acc epoch terpilih | val_acc epoch terakhir | Selisih vs B0 (jendela) | Putusan |
|---|---|---|---|---|---|
| B0 | — (pembanding) | 0,9977 | 0,9954 | — | dipakai |
| H1 | `lr` 3e-4 | 0,9977 | 0,9977 | +1 | setara, tapi loss akhir 0,0982 (B0: 0,0284) → belum konvergen |
| H2 | `lr` 3e-3 | 0,9954 | 0,9815 | −6 | ditolak; `val_acc` tidak stabil (dua kali jatuh ke 0,9468) |
| H3 | `dropout` 0 | 1,0000 | 0,9954 | 0 | setara; lihat bagian Regularisasi |
| H4 | tanpa BatchNorm | 1,0000 | 0,9444 | −22 | ditolak |

Pencarian ini sengaja sempit. Dengan 432 jendela validasi dan derau antarseed 2,7
jendela, grid yang lebih luas akan mengukur derau, bukan hyperparameter; anggaran 20
menit per run juga membatasi jumlah run yang masuk akal. Yang diuji adalah satu
hyperparameter optimisasi (laju belajar, dua arah) dan dua komponen regularisasi.
`batch`, `epoch`, dan `weight_decay` tidak dicari dan tetap pada nilai Sprint 1.

## Ablation (>= 2)

Dua ablation utama yang diminta kartu adalah **jendela** dan **bobot kelas**; keduanya
dijalankan. P1 ditambahkan untuk menjawab kekhawatiran PROTOKOL §10.

### W1 — bobot kelas seimbang

- **Komponen yang diubah:** bobot kelas pada `cross_entropy`, dari seragam menjadi
  kebalikan frekuensi (0:3,000 1:0,750 2:0,600 3:1,500).
- **Konfigurasi pembanding:** B0, seed 1, semua hyperparameter lain sama.
- **Alasan perubahan:** distribusi latih tidak seimbang, 252/1008/1260/504 jendela, jadi
  kelas 0 enam kali lebih jarang daripada kelas 2. Dugaannya kelas 0 kurang terwakili.
- **Dampaknya:** 0,9907 pada epoch terakhir, −2 jendela terhadap B0, **di dalam derau**
  (2,7 jendela). Tidak ada bukti perbaikan maupun kerugian. Masuk akal secara mekanis:
  kelas 0 ternyata sudah 100% benar tanpa bobot, jadi tidak ada kesalahan yang bisa
  diperbaiki bobot. Tidak dipakai di konfigurasi akhir.

### J1 — jendela 1 detik

- **Komponen yang diubah:** panjang jendela efektif, dari 2 detik (101 bingkai log-mel)
  menjadi 1 detik (50 bingkai pertama), geseran tetap 1 detik.
- **Konfigurasi pembanding:** B0, seed 1.
- **Alasan perubahan:** kalau 1 detik cukup, komputasi berkurang separuh, berguna di
  bawah anggaran 20 menit. Sekaligus menguji berapa banyak konteks waktu yang sebenarnya
  dipakai model, mengingat `AdaptiveAvgPool2d` merata-ratakan seluruh sumbu waktu.
- **Dampaknya:** 0,9838 pada epoch terakhir, **−5 jendela** terhadap B0, sedikit di luar
  derau, dengan durasi 106,8 detik lawan 200,1 detik — **47% lebih cepat**. Jadi konteks
  2 detik memang menyumbang, tetapi sumbangannya kecil dan harganya hampir dua kali waktu
  latih. Tidak dipakai di konfigurasi akhir karena anggaran 20 menit tidak sedang mendesak
  (B0 hanya 3,3 menit) sehingga akurasi lebih berharga daripada waktu; kalau anggaran
  mengetat di sprint berikutnya, J1 adalah penghematan pertama yang saya ambil. Karena
  tidak dipakai, `PROTOKOL.md` tidak perlu diubah.
- **Catatan pelaksanaan:** `src/protokol/data.py` **tidak** diubah. Jendela dipendekkan
  dengan memotong sumbu waktu pada log-mel yang sudah dihitung protokol. Jumlah contoh,
  pembagian ulangan, dan `data_hash` tidak berubah, jadi pembekuan Sprint 2 §11 tetap
  utuh. Kartu mengizinkan bentuk ini secara eksplisit ("atau geser 1 s").

### P1 — pita mel ≤ 1500 Hz

- **Komponen yang diubah:** masukan dibatasi pada 29 pita mel terendah (pusat tertinggi
  1453 Hz) dari 64; tinggi 35 pita dibuang.
- **Konfigurasi pembanding:** B0, seed 1.
- **Alasan perubahan:** PROTOKOL §10 menduga buzzer menutupi kipas. Kalau benar,
  membuang pita tinggi tempat energi buzzer berada seharusnya **menolong** deteksi kipas.
- **Dampaknya:** 0,3889 pada epoch terakhir, **−262 jendela**. Dugaan §10 tidak terbukti,
  dan arahnya berlawanan: pita tinggi bukan pengganggu, melainkan penopang seluruh
  kinerja. Rinciannya di bagian berikut.

## Pemantauan kesalahan (kipas 128 + buzzer)

Diminta kartu. Diukur dengan `models/122450048/analisis_kesalahan.py`, yang memetakan tiap
jendela validasi ke kondisi aslinya dengan mengulang urutan `muat()`. Kipas pada sesi ini
ber-PWM **0, 128, dan 255** (tiga tingkat; 24 kondisi = 3 × 2 × 2 × 2), bukan dua.

**Kekhawatiran §10 tidak terbukti.** Pada B0, W1, dan J1 kelompok kipas=128 & buzzer=1
sempurna, 72/72 jendela benar. Kesalahan yang tersisa justru di kipas=255:

| Varian | Kondisi salah | Pola | Tafsir |
|---|---|---|---|
| B0 | `k255-p0-b1-l0` | 2→3 | kipas penuh + buzzer, pompa dikira ada |
| W1, J1 | `k255-p200-b0-l0` | 2→1 | kipas penuh + pompa, satu alat tertutup |

Jadi kesulitannya bukan kipas yang terlalu lemah untuk terdengar, melainkan kipas penuh
yang menutupi atau menyerupai alat lain. Karena hanya satu jendela per varian, ini petunjuk
dan belum temuan; yang bisa dipastikan adalah kipas=128 + buzzer **tidak** menjadi sumber
kesalahan pada konfigurasi akhir.

**Lampu sebagai pengecoh bersih.** Pada ketiga varian baik, semua 216 jendela dengan
`lampu=255` benar. Model tidak terpancing menghitung alat bisu. Bahkan pada P1 yang rusak,
akurasi lampu=0 (0,5417) dan lampu=255 (0,5231) praktis sama, jadi tidak ada kebocoran
non-akustik.

**P1 memperlihatkan mekanismenya.** Tanpa pita di atas 1453 Hz:

| Kelompok | n | Akurasi |
|---|---|---|
| kipas=0, buzzer=0 | 72 | 0,9306 |
| kipas=0, buzzer=1 | 72 | **0,0694** |
| kipas=128, buzzer=0 | 72 | 0,4444 |
| kipas=128, buzzer=1 | 72 | 0,3056 |
| kipas=255, buzzer=0 | 72 | 0,6944 |
| kipas=255, buzzer=1 | 72 | 0,7500 |

Per buzzer: 0,6898 saat mati lawan 0,3750 saat hidup. Arah kesalahan 135 kurang hitung
lawan 67 lebih hitung, polanya `1→0`, `2→1`, `3→2`. Buzzer menjadi **tidak terlihat**
begitu pita tinggi dibuang; energinya memang di atas 1,5 kHz. Kelompok terburuk, kipas
mati dengan buzzer hidup (0,0694), adalah kasus buzzer satu-satunya sumber suara: hampir
seluruhnya ditebak nol. Sebaliknya kipas mati tanpa buzzer tetap 0,9306, karena pompa
berfrekuensi rendah masih terdengar — konsisten dengan akurasi pompa 0,6713 (hidup) lawan
0,3935 (mati) pada P1.

## Durasi latih

Anggaran kartu: maksimal 20 menit per run di CPU laptop. Dari `durasi_detik` tiap arsip:

| Run | Durasi | Catatan |
|---|---|---|
| B0 / konfigurasi akhir | 200,1 s (seed 3: 190,7 s) | 3,3 menit, 17% anggaran |
| W1 bobot kelas | 186,8 s | bobot tidak menambah biaya |
| J1 jendela 1 detik | 106,8 s | 47% lebih cepat dari B0 |
| P1 pita ≤1453 Hz | 92,4 s | 29 dari 64 pita |
| H1 lr 3e-4 | 184,7 s | |
| H2 lr 3e-3 | 192,4 s | |
| H3 dropout 0 | 189,3 s | |
| H4 tanpa BatchNorm | 182,0 s | BatchNorm tidak memperlambat secara berarti |

Run terlama 200,1 detik, jadi seluruh pekerjaan ini berada jauh di bawah anggaran. Hanya
dua varian yang mengurangi masukan (J1 memotong waktu, P1 memotong frekuensi) yang
terlihat lebih cepat, dan keduanya sebanding dengan pengurangan ukuran masukannya.

## Hasil 3 seed konfigurasi akhir

Konfigurasi akhir = B0: jendela 2 detik, 64 pita penuh, tanpa bobot kelas, BatchNorm
aktif, dropout 0,3, AdamW `lr 1e-3` `wd 1e-4`, batch 64, 12 epoch.

| Seed | val_acc (epoch terpilih) | val_macro_f1 | val_mae | Jendela salah | val_acc epoch terakhir |
|---|---|---|---|---|---|
| 1 | 0,997685 | 0,997579 | 0,002315 | 1/432 | 0,9954 |
| 2 | 1,000000 | 1,000000 | 0,000000 | 0/432 | 0,9931 |
| 3 | 0,997685 | 0,998439 | 0,002315 | 1/432 | 0,9838 |
| **Rerata ± sd** | **0,9985 ± 0,0013** | **0,9987 ± 0,0012** | **0,0015 ± 0,0013** | — | **0,9908 ± 0,0061** |

`results/122450048/metrics.json` berisi seed 3, seed terakhir yang dijalankan, sesuai
ketentuan bahwa berkas itu hanya menyimpan satu seed.

Metrik utama kasus ini menurut PROTOKOL §7 adalah Akurasi + MAE. MAE dihitung di `run.py`
karena `src/common/evaluate.py` tidak menghitungnya; `src/common/` tidak disentuh.

## Batasan yang perlu diketahui pembaca

1. **Tugas hampir saturasi.** Pada epoch terpilih, kesalahan 0–1 jendela dari 432.
   Perbandingan apa pun yang selisihnya di bawah ~3 jendela tidak bermakna. Karena itu
   putusan ablation di atas bersandar pada metrik epoch terakhir, dan dua dari lima varian
   hyperparameter dinyatakan "setara" alih-alih dipaksa jadi pemenang.
2. **Varian ablation satu seed.** Simpangan bakunya dipinjam dari tiga seed konfigurasi
   akhir. Selisih −5 jendela (J1) dan −6 jendela (H2) karena itu petunjuk sedang, bukan
   kuat.
3. **Angka validasi bias ke atas.** Lihat bagian pertama. Taksiran netral menunggu data
   uji pada sprint terakhir.
4. **Validasi hanya 1 ulangan.** Pertanyaan `porsi_val=0.25` (2 ulangan) yang diajukan
   pada PR protokol Sprint 1 masih relevan: dengan 2 ulangan, derau antarseed akan turun
   dan ablation seperti W1 dan J1 mungkin bisa diputuskan.
5. **Tiga jalur lain mungkin memakai aturan seleksi epoch yang berbeda.** Tabel komparasi
   `reports/hasil_komparasi.md` membandingkan `val_acc` antarjalur. Kalau satu jalur
   melaporkan epoch terbaik dan jalur lain epoch terakhir, perbandingannya tidak setara.
   Perlu disepakati tim sebelum Demo Sprint.

## Reproduksi

```
$py = "C:\Users\ASUS\AppData\Local\DSWorkbench\.venv-python-deep-learning\Scripts\python.exe"
$env:PYTHONIOENCODING="utf-8"
& $py models/122450048/run.py --seed 1 --tag B0
& $py models/122450048/run.py --seed 1 --tag W1 --bobot-kelas
& $py models/122450048/run.py --seed 1 --tag J1 --jendela-s 1
& $py models/122450048/run.py --seed 1 --tag P1 --pita-hz 1500
& $py models/122450048/run.py --seed 1 --tag H1 --lr 3e-4
& $py models/122450048/run.py --seed 1 --tag H2 --lr 3e-3
& $py models/122450048/run.py --seed 1 --tag H3 --dropout 0
& $py models/122450048/run.py --seed 1 --tag H4 --tanpa-bn
& $py models/122450048/run.py --seed 1
& $py models/122450048/run.py --seed 2
& $py models/122450048/run.py --seed 3
& $py models/122450048/analisis_kesalahan.py
```

Run ber-`--tag` menyimpan dan memulihkan `metrics.json` serta `pred_val.npy`, jadi
artefak resmi tetap berisi konfigurasi akhir dan *Periksa artefak* membandingkan yang
benar dengan HEAD. Arsip tiap varian ada di `results/122450048/ablation/<tag>.json`
beserta `<tag>_pred_val.npy`. Jalankan konfigurasi akhir **terakhir**, karena run tanpa
`--tag` memang menimpa `metrics.json`.

Angka epoch terpilih dan epoch terakhir pada dokumen ini disalin dari log terminal
kesebelas run tersebut. `run.py` kini mencetak dan mengarsipkan keduanya
(`epoch_terpilih`, `val_acc_epoch_akhir`, `bias_seleksi`), sehingga run berikutnya
tidak perlu dibaca dari log.
