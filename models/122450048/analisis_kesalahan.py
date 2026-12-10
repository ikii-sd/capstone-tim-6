"""Petakan kesalahan jendela validasi ke kondisi aslinya (Sprint 2, jalur CNN 122450048).

Kartu Sprint 2 meminta "pantau kesalahan kipas 128 + buzzer". `metrics.json` hanya
menyimpan metrik agregat, jadi skrip ini menyusun ulang metadata per jendela dengan
mengulang urutan yang sama seperti `data.muat()` -- rekaman demi rekaman, lalu
`data.potong()` -- sehingga baris ke-i prediksi bersesuaian dengan kondisi ke-i.

Tidak mengubah apa pun di `src/`. Hanya membaca `results/122450048/ablation/<tag>_pred_val.npy`.

Pemakaian:
    python models/122450048/analisis_kesalahan.py
    python models/122450048/analisis_kesalahan.py --tag B0 W1 J1 P1
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.protokol import data  # noqa: E402

NIM = "122450048"
ARSIP = AKAR / "results" / NIM / "ablation"


def metadata_validasi(lipatan: int = 0):
    """Kondisi, ulangan dan label tiap jendela validasi, pada urutan muat()."""
    kondisi, ulangan, y = [], [], []
    for r in data._baca_sesi():
        n = len(data.potong(r["audio"]))
        if n == 0:
            continue
        kondisi += [r["kondisi"]] * n
        ulangan += [int(r["ulangan"])] * n
        y += [int(r["y"])] * n

    kondisi = np.array(kondisi)
    ulangan = np.array(ulangan)
    y = np.array(y, dtype=np.int64)

    _, id_val, _ = data.bagi_ulangan(ulangan, lipatan)
    m = np.isin(ulangan, id_val)
    return kondisi[m], ulangan[m], y[m]


def pisah_kondisi(nama: str) -> dict[str, int]:
    """'k128-p1-b1-l0' -> {'kipas': 128, 'pompa': 1, 'buzzer': 1, 'lampu': 0}"""
    cocok = re.fullmatch(r"k(\d+)-p(\d+)-b(\d+)-l(\d+)", nama)
    if cocok is None:
        raise ValueError(f"nama kondisi tak dikenal: {nama}")
    k, p, b, l = (int(g) for g in cocok.groups())
    return {"kipas": k, "pompa": p, "buzzer": b, "lampu": l}


def laporkan(tag: str, kondisi, ulangan, y) -> None:
    berkas = ARSIP / f"{tag}_pred_val.npy"
    if not berkas.exists():
        print(f"[{tag}] lewat: {berkas} tidak ada")
        return

    pred = np.load(berkas)
    if len(pred) != len(y):
        raise SystemExit(
            f"[{tag}] panjang tidak cocok: prediksi {len(pred)}, metadata {len(y)}. "
            "Pastikan prediksi dibuat dari lipatan yang sama."
        )

    salah = pred != y
    print(f"\n=== {tag} ===")
    print(f"jendela salah {int(salah.sum())}/{len(y)}  (ulangan validasi {sorted(set(ulangan.tolist()))})")

    if salah.any():
        print("\nkesalahan per kondisi:")
        for nama in sorted(set(kondisi[salah].tolist())):
            m = kondisi == nama
            n_salah = int((salah & m).sum())
            benar_ke = sorted({f"{int(a)}->{int(b)}" for a, b in zip(y[m & salah], pred[m & salah])})
            print(f"  {nama:>18}  {n_salah:>3}/{int(m.sum()):<3} jendela   {', '.join(benar_ke)}")

    # Faktor per jendela. Tingkatnya diambil dari data, bukan diasumsikan:
    # kipas pada sesi ini ber-PWM 0/128/255, jadi mengandaikan dua tingkat akan
    # membuang sepertiga jendela dari ringkasan tanpa terlihat.
    bagian = [pisah_kondisi(n) for n in kondisi]
    faktor = {k: np.array([b[k] for b in bagian]) for k in ("kipas", "pompa", "buzzer", "lampu")}

    def baris_kelompok(label, m):
        n = int(m.sum())
        if n == 0:
            print(f"  {label}: tidak ada jendela")
            return 0
        akurasi = float((pred[m] == y[m]).mean())
        mae = float(np.abs(y[m] - pred[m]).mean())
        print(f"  {label}: n={n:<4} salah={int((pred[m] != y[m]).sum()):<4} "
              f"acc={akurasi:.4f}  mae={mae:.4f}")
        return n

    kipas, buzzer = faktor["kipas"], faktor["buzzer"]
    tingkat_kipas = sorted(set(kipas.tolist()))
    tingkat_buzzer = sorted(set(buzzer.tolist()))

    print(f"\nkelompok yang dipantau kartu (kipas x buzzer, tingkat kipas pada data: {tingkat_kipas}):")
    jumlah = 0
    for kv in tingkat_kipas:
        for bv in tingkat_buzzer:
            jumlah += baris_kelompok(f"kipas={kv:<3} buzzer={bv}", (kipas == kv) & (buzzer == bv))
    if jumlah != len(y):
        raise SystemExit(f"[{tag}] kelompok hanya mencakup {jumlah}/{len(y)} jendela; "
                         "ringkasan tidak lengkap, perbaiki skrip sebelum dipakai")

    for nama in ("kipas", "pompa", "buzzer", "lampu"):
        nilai = faktor[nama]
        catatan = "  (alat bisu / pengecoh)" if nama == "lampu" else ""
        print(f"\nper {nama}{catatan}:")
        for v in sorted(set(nilai.tolist())):
            baris_kelompok(f"{nama}={v:<4}", nilai == v)

    arah = int((pred < y).sum()), int((pred > y).sum())
    print(f"\narah kesalahan: kurang hitung {arah[0]}, lebih hitung {arah[1]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", nargs="+", default=["B0", "W1", "J1", "P1"])
    ap.add_argument("--lipatan", type=int, default=0)
    a = ap.parse_args()

    kondisi, ulangan, y = metadata_validasi(a.lipatan)
    print(f"metadata validasi: {len(y)} jendela, {len(set(kondisi.tolist()))} kondisi")
    for tag in a.tag:
        laporkan(tag, kondisi, ulangan, y)


if __name__ == "__main__":
    main()
