# Protokol evaluasi tim — Tim 6

Diisi Penjaga Data & Evaluasi pada Sprint 0, digabung ke `main` lewat *pull request* yang
disetujui pembimbing, lalu **dibekukan**. Perubahan setelah itu hanya lewat *pull request*
baru yang disetujui pembimbing.

| Butir | Isi |
|---|---|
| Kasus (dari kartu Kasus tim) | Taksiran jumlah alat bersuara yang menyala (t06) |
| Sumber dataset | Data primer meja, sesi otomatis `sesi-20261113-200606` (13 Nov 2026, 20.06–21.51 WIB, `simulasi=false`, log berakhir `Selesai`). Rencana: `rencana/t06-hitung-alat-suara.yaml` (seed 1006, 12 ulangan, kondisi 20 detik, jeda 2 detik). 288 kondisi = 24 kombinasi × 12 ulangan. Berkas yang menentukan `data_hash` tercantum di `data/MANIFEST.json`; pemeriksaan mutu di `data/CATATAN-SESI.md`. |
| Jenis tugas (`TUGAS`) | klasifikasi (jumlah alat bersuara 0–3) |
| Target / label | jumlah aktuator bersuara (kipas, pompa, buzzer) dari relay, otomatis; lampu pengecoh tidak dihitung |
| Ukuran data latih / validasi / uji | Per ulangan: 7 / 1 / 4 dari 12 ulangan. 18 jendela per kondisi. Jumlah jendela: **3024 / 432 / 1728** (total 5184). Sebaran kelas 0/1/2/3 per ulangan: 2 / 8 / 10 / 4 kondisi, jadi seimbang antar-bagian. |
| Cara split | Satuan pemisahan = **ulangan**: semua jendela dari satu ulangan berada di satu bagian (jendela saling tumpang tindih 1 detik). 12 ulangan dibagi 3 lipatan @ 4 ulangan (acak tetap, seed 2026); uji = 1 lipatan (`lipatan=0` → uji ulangan 7, 2, 10, 9; validasi ulangan 1). Sisa 8 ulangan dibagi dengan `split.indeks` seed 2026, porsi validasi bawaan 10 % → 7 latih, 1 validasi. `muat()` gagal otomatis bila ada ulangan di lebih dari satu bagian. |
| Metrik utama untuk komparasi | Akurasi dan MAE (selisih jumlah alat prediksi dan sebenarnya), sesuai kartu Kasus dan `rencana/*.yaml`. **Perlu keputusan pembimbing:** `src/common/evaluate.py` (milik starter, tidak boleh diubah) menghitung `acc` dan `macro_f1` untuk tugas klasifikasi, bukan MAE, dan tabel `run_all.py` hanya memuat `val_acc` dan `val_macro_f1`. Pilihan: (a) MAE dihitung terpisah dan dilaporkan di `reports/`, atau (b) metrik komparasi diubah menjadi Akurasi + macro-F1. |
| Praproses yang sama untuk semua model | Audio mono 16 kHz dari `audio/`. Audio meja direkam sebagai 106 potongan WAV berurutan (±60 detik), bukan satu berkas per kondisi, sehingga tiap kondisi diiris dari garis waktu `t_mulai_host` memakai `audio_index.csv`. Buang 1 detik pertama tiap kondisi (20 detik); jendela 2 detik bergeser 1 detik (18 jendela per kondisi); log-mel 64 pita (FFT 1024, geseran 320 sampel, 0–8000 Hz) → bentuk (64, 101); normalisasi per pita mel dari data latih saja. Batas antar-potongan WAV meleset beberapa sampel (buffer perekam); celah ≤ 5 ms diisi interpolasi linear dan dihitung, celah lebih panjang membuat pemuatan gagal. Pada sesi ini total 763 sampel (47,7 ms dari 5760 detik) ditambal. |
| Anggaran komputasi per run | ≤ 20 menit CPU laptop (atau yang disetujui pembimbing). `muat()` pada data asli ≈ 7 detik; dipanggil dua kali per run (di `run.py` dan `evaluate.py`), jadi cache belum diperlukan. |
| Evaluasi data uji | sekali, oleh Penjaga Data, pada sprint terakhir (`--final`) |
| `data_hash` saat dibekukan | `c52baed61837192bf56ffc47d2b70a88` (dari `data/MANIFEST.json`; cocokkan dengan `results/baseline/metrics.json` setelah baseline dijalankan) |

Empat parameter log-mel (FFT 1024, geseran 320 sampel, 0–8000 Hz, 64 pita) adalah usulan tim dan
masih perlu dikonfirmasi pembimbing. Jumlah pita dan panjang jendela mengikuti kartu Kasus
(log-mel 64 pita, 2 detik); FFT dan geseran dipilih agar satu jendela 2 detik menjadi tepat
101 bingkai.

Disetujui pembimbing pada: … (tautan *pull request*)

---

## Protokol Sprint 2 — Pembekuan Data dan Eksperimen

### 1. Tujuan Sprint 2

Sprint 2 melanjutkan eksperimen Sprint 1 dengan mempertahankan dataset dan protokol evaluasi yang sama. Fokus utama adalah pemenuhan DoD A melalui eksperimen yang terukur, pengujian tiga seed, dan ablation study, kemudian dilanjutkan dengan pengembangan prototipe B-min.

Tidak dilakukan pengambilan data baru maupun perubahan label pada dataset Sprint 1.

### 2. Identitas dan Integritas Dataset

Dataset yang digunakan adalah sesi `sesi-20261113-200606`, tanggal 13 November 2026, pukul 20.06–21.51 WIB, dengan 288 kondisi eksperimen yang terdiri atas 24 kombinasi dan 12 ulangan.

Hasil verifikasi integritas:

- Seluruh tujuh CSV pada repository identik dengan CSV pada folder sesi asli.
- Seluruh 106 file WAV sesuai dengan SHA-256 manifest sesi.
- Berkas `rencana.yaml` sesuai dengan manifest sesi.
- Sebanyak 114 dari 115 berkas lolos pemeriksaan SHA-256.
- Berkas `log.txt` memiliki perbedaan hash dan ukuran, yaitu 2105 bytes dibandingkan 2002 bytes pada manifest. Penyebab perbedaan belum teridentifikasi. Isi log tetap menunjukkan 288/288 kondisi selesai dan status akhir Selesai.
- Tidak dilakukan perubahan terhadap dataset maupun manifest sesi asli untuk menyesuaikan hasil verifikasi.

### 3. Pembekuan Data Hash

Hash tujuh CSV tanpa parameter split:

`49995c7fa09a800959bab64782bb80fa`

Hash berdasarkan evaluator resmi dengan parameter `split:2026`:

`ffcb1966eec8bf6b285607a0e19e97c0`

Hasil pemeriksaan menunjukkan bahwa seluruh 14 artefak `metrics.json` yang tersedia menggunakan hash evaluator tersebut.

Terdapat perbedaan dengan hash yang tercantum pada backlog #24, yaitu:

`8805576847d265c514a619e9bb248f7d`

Perbedaan ini memerlukan konfirmasi pembimbing. Untuk sementara, hash hasil perhitungan evaluator dipertahankan sebagai identitas dataset yang terverifikasi. Tidak dilakukan manipulasi data, manifest, maupun mekanisme perhitungan hash.

### 4. Pembekuan Pembagian Dataset

Pembagian dataset tetap dilakukan berdasarkan unit ulangan, bukan berdasarkan jendela audio secara acak.

- Seed split: 2026.
- Fold: 0.
- Train: ulangan 3, 4, 5, 6, 8, 11, dan 12.
- Validation: ulangan 1.
- Test: ulangan 2, 7, 9, dan 10.

Jumlah jendela berdasarkan konfigurasi Sprint 1:

- Train: 3024 jendela.
- Validation: 432 jendela.
- Test: 1728 jendela.
- Total: 5184 jendela.

Tidak diperbolehkan adanya unit ulangan yang muncul pada lebih dari satu subset.

### 5. Pembekuan Preprocessing

Konfigurasi utama preprocessing mengikuti Sprint 1:

- Sample rate: 16000 Hz.
- Durasi kondisi: 20 detik.
- Pembuangan awal rekaman: 1 detik.
- Panjang jendela: 2 detik.
- Pergeseran jendela: 1 detik.
- Jumlah mel bins: 64.
- FFT: 1024.
- Hop length: 320.
- Rentang frekuensi: 0–8000 Hz.
- Dimensi log-mel: 64 × 101.
- Normalisasi dihitung hanya berdasarkan data train dan diterapkan menggunakan statistik yang sama pada validation dan test.

Perubahan panjang jendela atau konfigurasi preprocessing untuk kebutuhan ablation study wajib didokumentasikan secara terpisah. Perubahan tidak boleh menggantikan konfigurasi utama secara diam-diam.

### 6. Pengujian dan Pencegahan Data Leakage

Pengujian protokol dilakukan menggunakan `tests/test_protokol.py`.

Perintah pengujian:

`python -m pytest tests/test_protokol.py -v`

Hasil pengujian awal: 12/12 PASS.

Pengujian mencakup konfigurasi preprocessing, pemotongan jendela, dimensi log-mel, konsistensi pembagian ulangan, reproduktibilitas split, pencegahan kebocoran data, dan aturan pembentukan label.

Pengujian menggunakan data sintetis dan tidak melakukan evaluasi terhadap data test eksperimen.

### 7. Ketentuan Eksperimen Sprint 2

Eksperimen model menggunakan pembagian dataset dan konfigurasi utama yang sama agar hasil antararsitektur dapat dibandingkan secara adil.

Pengujian tiga seed dilakukan tanpa mengubah seed pembagian dataset. Setiap eksperimen mencatat konfigurasi, seed eksperimen, data_hash, hasil evaluasi validation, dan perubahan yang dilakukan.

Metrik pembanding tetap mengikuti ketentuan kasus Tim 6, yaitu Accuracy dan MAE. Macro F1 dari evaluator klasifikasi dapat dicatat sebagai metrik tambahan. MAE yang tidak tersedia pada evaluator klasifikasi dihitung dan dilaporkan secara terpisah.

Ablation study wajib mencatat komponen yang diubah, konfigurasi pembanding, alasan perubahan, dan dampaknya terhadap hasil validation.

### 8. Perlindungan Data Uji

Ulangan 2, 7, 9, dan 10 tetap ditetapkan sebagai data test pada split resmi fold 0.

Data test tidak boleh digunakan untuk training, pemilihan model, penyesuaian hyperparameter, ablation study, maupun pemilihan contoh inferensi selama Sprint 2.

Berdasarkan pemeriksaan Penjaga Data pada 10 Desember 2026, kelima artefak metrics.json resmi Sprint 2 memiliki data_hash yang sama dengan MANIFEST tim dan n_test=0. Artefak tersebut hanya melaporkan hasil validasi.

Artefak evaluasi test historis tercatat pada commit 265b67e tanggal 18 November 2026 dalam results/123450110/test_metrics.json, sebelum Sprint 2. Asal perintah, seed, dan split aktual yang menghasilkan artefak tersebut masih memerlukan klarifikasi pemilik artefak.

Metrik test historis tidak digunakan dalam tabel komparasi Sprint 2. Integrasi Sprint 2 menggunakan hasil validasi konfigurasi akhir masing-masing model.

Perintah `--final` hanya boleh dijalankan oleh Penjaga Data pada evaluasi akhir yang diizinkan pembimbing.

### 9. Persiapan Prototipe B-min

Persiapan prototipe menggunakan contoh inferensi dari subset non-test yang mencakup:

- Kondisi tanpa alat bersuara.
- Kondisi satu alat bersuara.
- Kondisi dua atau tiga alat bersuara.
- Kondisi kipas PWM 128 apabila tersedia.

Pengujian prototipe mencatat ukuran artefak model dalam KB dan waktu inferensi CPU dalam milidetik per jendela.

### 10. Keterbatasan Dataset

Dataset berasal dari satu sesi pengambilan data pada satu ruangan sehingga kemampuan generalisasi terhadap ruangan dan kondisi akustik lain belum dapat disimpulkan.

Kanal pengukuran arus pompa tidak tersedia pada `daya.csv`. Status pompa tetap mengacu pada `aktuator.csv` dan `label.csv`.

Kesalahan klasifikasi yang menjadi perhatian meliputi kemungkinan suara buzzer menutupi suara kipas serta kesulitan membedakan kipas PWM 128 dengan kondisi tanpa alat bersuara.

### 11. Perubahan dari Sprint 1

Tidak terdapat perubahan dataset, aturan label, pembagian ulangan, maupun konfigurasi preprocessing utama.

Perubahan Sprint 2 meliputi:

- Dokumentasi pembekuan protokol.
- Penambahan pengujian otomatis pemotongan jendela dan pembagian dataset.
- Verifikasi integritas dataset berdasarkan manifest sesi.
- Pemeriksaan konsistensi data_hash antarartefak model.
- Penetapan aturan ablation study dan eksperimen tiga seed.
- Penegasan perlindungan data test.
- Persiapan pengukuran performa prototipe B-min.

Status pembekuan: menunggu konfirmasi pembimbing terkait perbedaan data_hash pada backlog #24.
