# Validasi Artefak Baseline — Sprint 2

**Tanggal pemeriksaan:** 10 Desember 2026

**Model:** MFCC mean/std + Random Forest, 26 koefisien (52 fitur)

**Dataset:** Data primer sesi-20261113-200606

**Status validasi lokal:** PASS

Dokumen ini memperbarui pemeriksaan Backlog #8 (28 November 2026) yang mencatat
konfigurasi Sprint 1 dengan 13 koefisien dan Accuracy 0,912037. Konfigurasi akhir Sprint 2
memakai 26 koefisien; perubahan dan ablationnya tercatat di
[catatan Analis](../../reports/baseline/SPRINT-2-NONDL.md).

## Hasil Pemeriksaan

| Pemeriksaan | Hasil |
|---|---|
| Struktur metrics.json | Valid |
| Data hash manifest | ffcb1966eec8bf6b285607a0e19e97c0 |
| Data hash evaluator | ffcb1966eec8bf6b285607a0e19e97c0 |
| Data hash metrics.json | ffcb1966eec8bf6b285607a0e19e97c0 |
| Parameter split | split:2026 |
| Seed artefak | 3 |
| Validation Accuracy | 0.953704 |
| Validation MAE | 0.046296 |
| Validation Macro F1 | 0.959462 |
| Jumlah prediksi validasi | 432 |
| Jumlah prediksi test | 0 |
| Kesesuaian CSV sesi | Sesuai |
| Kebocoran antarulangan pada split protokol | Tidak ditemukan |

## Reproduksi Pemeriksaan

```bash
python -m src.baseline.validate_artifacts
```

Variabel lingkungan SESI harus mengarah ke folder dataset primer asli dan DATA_SINTETIS tidak boleh aktif.

## Artefak Pendukung

- [Metrics](metrics.json)
- [Prediksi validasi](pred_val.npy)
- [Laporan validasi](artifact_validation.json)
- [Catatan Analis Sprint 2](../../reports/baseline/SPRINT-2-NONDL.md)
- [Arsip varian ablation](ablation/)
- [Script validasi](../../src/baseline/validate_artifacts.py)
- [Kode baseline](../../src/baseline/mfcc_rf.py)

## Kesimpulan

Hasil perhitungan ulang metrik sesuai dengan artefak baseline. Ketiga data_hash telah
sesuai dengan mekanisme evaluator resmi.

Angka pada tabel di atas adalah **seed 3**, karena `metrics.json` hanya menyimpan satu
seed. Angka yang dipakai sebagai acuan pembanding adalah rerata tiga seed konfigurasi
akhir: **Accuracy 0,9707 ± 0,0187 dan MAE 0,0293 ± 0,0187**, dengan simpangan antarseed
setara 8,1 jendela dari 432. Simpangan sebesar itu perlu disebut bersama reratanya;
angka satu seed pada konfigurasi ini tidak mewakili kinerjanya.

Pemeriksaan ini merupakan validasi lokal dan bukan hasil pemeriksaan resmi Workbench
maupun evaluasi data test akhir.
