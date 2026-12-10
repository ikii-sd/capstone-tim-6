"""Satu perintah reproduksi tim.

    python run_all.py [--seeds 1 2 3] [--final] [--hanya <nim> ...]

Menjalankan pembanding non-DL dan ``models/<nim>/run.py`` setiap anggota untuk tiap seed,
lalu merakit ``reports/hasil_komparasi.md`` dari ``results/*/metrics.json``.

``metrics.json`` hanya menyimpan seed terakhir, jadi runner membaca berkas itu segera
sesudah tiap run dan menyimpan nilainya, sehingga rerata +- simpangan baku antarseed dapat
dihitung tanpa bergantung pada berkas yang sudah tertimpa.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parent


def jalankan(perintah: list[str]) -> None:
    print("$", " ".join(perintah), flush=True)
    subprocess.run(perintah, check=True, cwd=AKAR)


def baca(nama: str) -> dict:
    return json.loads((AKAR / "results" / nama / "metrics.json").read_text("utf-8"))


def rerata_sb(nilai: list[float], ndesimal: int = 4) -> str:
    """'0.9985 +- 0.0013'; satu seed tidak punya simpangan baku."""
    bersih = [v for v in nilai if v is not None]
    if not bersih:
        return "—"
    if len(bersih) == 1:
        return f"{bersih[0]:.{ndesimal}f}"
    return (f"{statistics.mean(bersih):.{ndesimal}f} ± "
            f"{statistics.stdev(bersih):.{ndesimal}f}")


def nilai_metrik(daftar: list[dict], kunci: str) -> list[float]:
    return [h.get("metrik", {}).get(kunci) for h in daftar]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--hanya", nargs="*", default=None, help="NIM tertentu saja")
    ap.add_argument("--tanpa-baseline", action="store_true")
    a = ap.parse_args()

    ringkas: dict[str, list[dict]] = {}

    # Pembanding non-DL dijalankan untuk setiap seed, bukan hanya seed pertama, supaya
    # barisnya di tabel memuat rerata +- simpangan baku seperti jalur lainnya.
    if not a.tanpa_baseline:
        for s in a.seeds:
            jalankan([sys.executable, "-m", "src.baseline.mfcc_rf", "--seed", str(s)])
            ringkas.setdefault("baseline", []).append(baca("baseline"))

    anggota = sorted(p for p in (AKAR / "models").iterdir() if p.is_dir() and (p / "run.py").exists()
                     and p.name != "TEMPLATE" and (a.hanya is None or p.name in a.hanya))
    for m in anggota:
        for s in a.seeds:
            perintah = [sys.executable, str(m / "run.py"), "--seed", str(s)]
            if a.final and s == a.seeds[-1]:
                perintah.append("--final")
            jalankan(perintah)
            ringkas.setdefault(m.name, []).append(baca(m.name))

    # Tabel utama: satu baris per jalur, rerata +- simpangan baku antarseed.
    utama = ["| Jalur | Model | Seed | val_acc | val_macro_f1 | test_acc | durasi (s) | perangkat |",
             "|---|---|---|---|---|---|---|---|"]
    for nama, daftar in ringkas.items():
        h = daftar[-1]
        seeds = ", ".join(str(x.get("seed")) for x in daftar)
        durasi = [x.get("durasi_detik") for x in daftar]
        utama.append(
            f"| {nama} | {h.get('model', '')} | {seeds} | "
            f"{rerata_sb(nilai_metrik(daftar, 'val_acc'))} | "
            f"{rerata_sb(nilai_metrik(daftar, 'val_macro_f1'))} | "
            f"{rerata_sb(nilai_metrik(daftar, 'test_acc'))} | "
            f"{rerata_sb([float(d) for d in durasi if d is not None], 1)} | "
            f"{h.get('perangkat', '')} |"
        )

    # Tabel pendukung: nilai mentah tiap seed, sebagai bukti di balik rerata di atas.
    rinci = ["| Jalur | Model | seed | val_acc | val_macro_f1 | test_acc | durasi (s) |",
             "|---|---|---|---|---|---|---|"]
    for nama, daftar in ringkas.items():
        for h in daftar:
            mt = h.get("metrik", {})
            test = mt.get("test_acc")
            rinci.append(
                f"| {nama} | {h.get('model', '')} | {h.get('seed')} | "
                f"{mt.get('val_acc', float('nan')):.6f} | {mt.get('val_macro_f1', float('nan')):.6f} | "
                f"{'—' if test is None else f'{test:.6f}'} | {h.get('durasi_detik', 0):.1f} |"
            )

    isi = ["# Hasil komparasi (dibangkitkan run_all.py)", "",
           f"Seed: {', '.join(str(s) for s in a.seeds)}. "
           "Nilai adalah rerata ± simpangan baku sampel antarseed; "
           "satu seed ditulis tanpa simpangan baku.", "",
           "## Ringkasan", "", *utama, "",
           "## Nilai tiap seed", "", *rinci, ""]

    (AKAR / "reports").mkdir(exist_ok=True)
    out = AKAR / "reports" / "hasil_komparasi.md"
    out.write_text("\n".join(isi), encoding="utf-8")
    print("tabel komparasi ->", out.relative_to(AKAR))


if __name__ == "__main__":
    main()
