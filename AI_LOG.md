# AI_LOG — <Nama tim>

Satu baris per pemakaian AI yang bermakna (ChatGPT, Claude, Copilot, Bravais, dan sejenisnya).
Ringkas dan jujur; transkrip penuh tidak diminta. Yang dinilai bukan "pakai AI atau tidak",
melainkan "mengerti atau tidak" — isi kolom terakhir dengan apa yang Anda ubah dari keluarannya.

| Tanggal | Siapa (NIM) | Alat | Untuk apa | Apa yang diubah dari keluarannya |
|---|---|---|---|---|
| 2026-11-03 | 12345678 | Copilot | kerangka DataLoader | ganti normalisasi, tambah seed worker |
| 2026-11-09 | 122450138 | Codex | Backlog #13: kerangka Transfer Learning dan uji sintetis | Adaptasi PANNs Cnn6 pada log-mel tim dan integrasi dengan evaluator starter. |
| 2026-11-15 | 122450048 | Claude (Opus 5) | Mengisi `_baca_sesi()` di `src/protokol/data.py`: membaca `label.csv` dan `audio_index.csv`, lalu mengiris tiap kondisi dari potongan WAV yang kontinu | Tidak diterima begitu saja. Saya jalankan sendiri `uji_data`, baseline, dan `run.py` di laptop sampai angkanya cocok dengan PROTOKOL.md (3024/432/1728), dan saya telusuri peringatan "rekaman PALSU" sampai jelas itu berasal dari uji bagian 7 yang memang menyetel `DATA_SINTETIS` sendiri, bukan dari data yang dipakai |
| 2026-11-15 | 122450048 | Claude (Opus 5) | Pemeriksaan mutu sesi `20261113-200606` (`data/CATATAN-SESI.md`), pengisian `PROTOKOL.md` dan `data/MANIFEST.json`, serta penambahan uji pemotong audio di `uji_data.py` | Saya cocokkan sarannya dengan dokumen tugas dan dua kali mengoreksi arah kerjanya: saran menjalankan ulang tiga seed saya batalkan setelah memastikan dokumen metode hanya mewajibkan tiga seed untuk konfigurasi akhir, dan saya menangkap bahwa kartu #6 terlewat karena pengerjaan langsung melompat ke CNN |
| 2026-11-16 | 122450138 | Google Antigravity | Backlog #13: fine-tuning bertingkat PANNs Cnn6 pada data meja `sesi-20261113-200606`, pencarian hyperparameter, 3 studi ablasi, evaluasi 3 seed, serta skrip ekspor dan verifikasi ONNX (`export_onnx.py`) | Mengubah mode dari ekstraktor beku penuh (`val_acc` 0.7593) menjadi *partial fine-tuning* (`conv_block4` + `fc1` + *head*, `val_acc` 0.9483 ± 0.0058), menolak kalibrasi ulang BatchNorm mentah (*AdaBN*) setelah uji empiris menunjukkan penurunan akurasi, dan memverifikasi kesamaan logit PyTorch vs ONNX Runtime pada 432 jendela validasi |
| 2026-11-25 | 122450138 | Codex | Audit tim, perbaikan pencatatan TL, uji 3 seed dan 2 ablasi, verifikasi ONNX dan latensi CPU | Perangkat dan normalisasi dicatat sesuai kode; prediksi dan metadata konfigurasi diarsipkan; laporan memakai hasil pengujian ulang. |
| 2026-11-26 | 122450138 | Codex | Menindaklanjuti pengembalian Backlog 14, validasi artefak dan telusur Log Sprint | Metadata hash manifest dihitung dengan rumus evaluator resmi dan hash tanpa split dipertahankan; validator menolak hash salah serta menelusuri konfigurasi tiga seed. |
| 2026-12-09 | 122450138 | Codex | T-20 dan T-28: audit cabang anggota, uji learning rate TL, verifikasi artefak, dan penyusunan laporan/log Sprint 2 | Codex memakai split dan evaluator tim, membedakan hasil lama dari percobaan Sprint 2, dan menandai hasil yang belum terbukti. Perubahan dari peninjauan Rizqi belum dicatat. |
