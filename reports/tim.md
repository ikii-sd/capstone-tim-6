# Laporan Sprint 2 — Tim 6, Ruang Cerdas 5 Volt

## Ringkasan

Tim membandingkan CNN, Transfer Learning PANNs Cnn6, Transformer, Autoencoder,
dan pembanding MFCC + Random Forest untuk menaksir jumlah alat bersuara aktif
(0–3) dari audio meja. Lampu berfungsi sebagai pengecoh.

## Protokol

Sesi primer 13 November 2026 mencakup 288 kondisi. Input adalah audio mono 16 kHz,
jendela dua detik dengan langkah satu detik dan Log-Mel 64 pita. Split seed 2026
memisahkan ulangan menjadi 3.024 jendela latih, 432 validasi dan 1.728 cadangan uji
pada fold 0. Normalisasi memakai statistik latih. Komparasi berikut memakai
validasi, dengan simpangan baku sampel antar-seed. Hash evaluator dihitung
ulang dari tujuh CSV dan parameter split, menghasilkan
`ffcb1966eec8bf6b285607a0e19e97c0`. Protokol #24 mencatat hash berbeda pada
kartu dan masih menunggu konfirmasi pembimbing. Pemeriksaan SHA-256 dan
ukuran 106 WAV lokal cocok dengan manifest sesi. Dari sembilan entri non-WAV,
hanya log.txt yang berbeda.

## Hasil

| Jalur | Bukti | Accuracy | MAE | Macro-F1 |
|---|---|---:|---:|---:|
| Transfer Learning | [Konfigurasi akhir](122450138/SPRINT-2-TL.md), seed 1–3 | 0.948302 ± 0.012749 | 0.051698 ± 0.012749 | 0.948312 ± 0.012376 |
| Transformer | Konfigurasi Sprint 2, seed 1–3, prediksi dari cabang Ihsan | 0.925154 ± 0.051778 | 0.074846 ± 0.051778 | 0.905693 ± 0.043369 |
| Autoencoder | [E1-W0-ep40](../results/123450077/sprint2/summary.json), seed 1–3 | 0.787037 ± 0.022798 | 0.212963 ± 0.022798 | 0.825252 ± 0.028831 |
| CNN | Bukti Sprint 1 pada main, seed 3 | 0.997685 | 0.002315 | 0.998439 |
| MFCC + Random Forest | Bukti Sprint 1 pada main, seed 2026 | 0.912037 | 0.087963 | 0.895914 |

Accuracy dan MAE dihitung ulang dari prediksi tersimpan dan label validasi
lokal untuk kelima jalur. Macro-F1 TL, Transformer dan AE juga dihitung ulang. Artefak tersebut memiliki n_test=0.
Repo juga memiliki `results/123450110/test_metrics.json` sejak commit [265b67e](https://github.com/ikii-sd/capstone-tim-6/commit/265b67e).
Riwayat evaluasi file tersebut perlu dikonfirmasi kepada Penjaga Data sebelum
menyatakan bahwa data uji belum pernah dibuka. Angkanya tidak masuk tabel ini.

## Analisis

Ablasi TL menunjukkan penurunan rata-rata saat seluruh backbone dibekukan atau
saat dropout dan weight decay dilepas bersamaan. Pada tiga seed konfigurasi akhir,
kesalahan TL terbanyak mengarah dari kelas 3 ke 2. Transformer menunjukkan
simpangan Accuracy antar-seed lebih besar daripada TL pada fold validasi ini.
CNN dan baseline belum memiliki bukti Sprint 2 yang setara pada cabang yang diaudit.

## Rekomendasi

Finalisasi pemilihan purwarupa setelah #19 dan #23 menyumbang bukti Sprint 2.
Bandingkan ukuran ONNX dan latensi CPU batch 1 dengan cakupan dan perangkat
identik. TL memiliki bukti ekspor terdahulu 18.103,92 KiB dan latensi model
21,700 ms untuk log-mel ke logits. Angka itu belum mencakup pemotongan dan
ekstraksi fitur audio. Pengukuran purwarupa terpilih masih menunggu #26.
Perintah target #25 adalah `python run_all.py --seeds 1 2 3`. Pada
commit [74cacad](https://github.com/ikii-sd/capstone-tim-6/commit/74cacad) runner memanggil run.py generik dan baseline satu seed,
sehingga belum membuktikan integrasi konfigurasi akhir dan tabel Sprint 2.

## Pembagian kerja

| Anggota | NIM | Jalur dan tanggung jawab | Bukti audit GitHub |
|---|---|---|---|
| David Boby C. Nainggolan | 122450048 | CNN #19, integrasi #25, portofolio #27 | [5c34000](https://github.com/ikii-sd/capstone-tim-6/commit/5c34000) dan [5f1566b](https://github.com/ikii-sd/capstone-tim-6/commit/5f1566b) berisi bukti Sprint 1. Run empat jalur melewati baseline dan menggunakan argumen bawaan. |
| Ahmad Rizqi | 122450138 | TL #20, laporan dan koordinasi #28 | [Eksperimen TL](122450138/SPRINT-2-TL.md), [catatan sprint](../sprint/sprint-2/122450138.md), [AI Log](../AI_LOG.md). |
| Wan Nashwa Alhasni Yuska | 123450077 | AE #22 dan protokol #24 | [651d396](https://github.com/ikii-sd/capstone-tim-6/commit/651d396) masuk melalui [PR #39](https://github.com/ikii-sd/capstone-tim-6/pull/39) dan memuat ablasi serta hasil final tiga seed. Protokol [d9414a7](https://github.com/ikii-sd/capstone-tim-6/commit/d9414a7) mencatat selisih hash kartu. |
| Ihsan Maulana Yusuf | 123450110 | Transformer #21 dan purwarupa #26 | [PR #40](https://github.com/ikii-sd/capstone-tim-6/pull/40) memuat dua ablasi dan metrik tiga seed. Commit cabang [c230037](https://github.com/ikii-sd/capstone-tim-6/commit/c230037) menambah prediksi. Bukti B-min belum ditemukan pada snapshot audit. |
| Belum teridentifikasi | — | Pembanding non-DL #23 | Baseline lama tersedia. Belum ditemukan seri ablation dan tiga seed Sprint 2. |
