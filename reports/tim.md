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

### Bukti purwarupa B-min — kandidat CNN B0

Ekspor CNN B0 ke ONNX telah berhasil dilakukan pada cabang Ihsan untuk memenuhi sebagian Backlog #26. Evaluasi menggunakan 432 sampel validasi dengan hasil Accuracy 0.997685. Prediksi ONNX identik dengan PyTorch pada seluruh sampel validasi.

Ukuran total artefak ONNX, termasuk berkas bobot eksternal, adalah 98.08 KB. Pengukuran pada CPU menghasilkan median latensi model saja sebesar 0.2149 ms dan median latensi end-to-end sebesar 2.26085 ms. Pengukuran end-to-end mencakup ekstraksi log-mel, normalisasi, dan inferensi satu jendela audio 2 detik, tanpa pembacaan berkas audio dari disk.

Lima contoh inferensi diambil dari data validasi. Empat contoh diprediksi dengan benar dan satu contoh mengalami kesalahan prediksi dari label 2 menjadi 1. Tidak ada data uji yang digunakan. Rincian hasil tersedia pada `models/123450110/bmin/benchmark_results.json` dan `models/123450110/bmin/validation_examples.json`.

Hasil ini merupakan bukti pengukuran kandidat CNN B0, bukan keputusan final pemilihan jalur. Penetapan purwarupa final tetap menunggu hasil pembanding Backlog #25.

## Analisis

Pengukuran awal purwarupa CNN B0 pada cabang Ihsan menunjukkan Accuracy validasi sebesar 0.997685 dengan ukuran total artefak ONNX 98.08 KB. Median latensi end-to-end untuk satu jendela audio 2 detik adalah 2.26085 ms. Hasil ini menunjukkan bahwa CNN B0 memiliki performa validasi dan biaya inferensi yang menjanjikan sebagai kandidat purwarupa. Namun, hasil tersebut belum dapat dijadikan dasar pemilihan final sebelum dibandingkan dengan jalur lain berdasarkan hasil Backlog #25.

## Rekomendasi

Finalisasi pemilihan purwarupa dilakukan setelah hasil Backlog #25 tersedia. Kandidat CNN B0 pada Backlog #26 telah memiliki bukti ekspor ONNX, ukuran artefak 98.08 KB, dan median latensi end-to-end 2.26085 ms untuk satu jendela audio 2 detik. Hasil tersebut perlu dibandingkan dengan jalur lain menggunakan cakupan pengukuran dan perangkat yang setara. Pemilihan akhir mempertimbangkan performa validasi, ukuran artefak, serta latensi CPU, bukan hanya Accuracy tertinggi.

Perintah target #25 adalah `python run_all.py --seeds 1 2 3`. Pada commit [74cacad](https://github.com/ikii-sd/capstone-tim-6/commit/74cacad), runner memanggil run.py generik dan baseline satu seed, sehingga belum membuktikan integrasi konfigurasi akhir dan tabel Sprint 2.


## Pembagian kerja

| Anggota | NIM | Jalur dan tanggung jawab | Bukti audit GitHub |
|---|---|---|---|
| David Boby C. Nainggolan | 122450048 | CNN #19, integrasi #25, portofolio #27 | [5c34000](https://github.com/ikii-sd/capstone-tim-6/commit/5c34000) dan [5f1566b](https://github.com/ikii-sd/capstone-tim-6/commit/5f1566b) berisi bukti Sprint 1. Run empat jalur melewati baseline dan menggunakan argumen bawaan. |
| Ahmad Rizqi | 122450138 | TL #20, laporan dan koordinasi #28 | [Eksperimen TL](122450138/SPRINT-2-TL.md), [catatan sprint](../sprint/sprint-2/122450138.md), [AI Log](../AI_LOG.md). |
| Wan Nashwa Alhasni Yuska | 123450077 | AE #22 dan protokol #24 | [651d396](https://github.com/ikii-sd/capstone-tim-6/commit/651d396) masuk melalui [PR #39](https://github.com/ikii-sd/capstone-tim-6/pull/39) dan memuat ablasi serta hasil final tiga seed. Protokol [d9414a7](https://github.com/ikii-sd/capstone-tim-6/commit/d9414a7) mencatat selisih hash kartu. |
| Ihsan Maulana Yusuf | 123450110 | Transformer #21 dan purwarupa #26 | [PR #40](https://github.com/ikii-sd/capstone-tim-6/pull/40) memuat dua ablasi dan metrik tiga seed. Commit cabang [c230037](https://github.com/ikii-sd/capstone-tim-6/commit/c230037) menambah prediksi. Bukti B-min belum ditemukan pada snapshot audit. |
| Belum teridentifikasi | — | Pembanding non-DL #23 | Baseline lama tersedia. Belum ditemukan seri ablation dan tiga seed Sprint 2. |
