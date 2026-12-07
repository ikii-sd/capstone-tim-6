
"""Pengujian protokol evaluasi Tim 6 - Sprint 2."""

import numpy as np
import pytest

from src.protokol import data
from src.common import split


def test_parameter_protokol():
    assert data.SR == 16000
    assert data.DURASI_S == 20
    assert data.JENDELA_S == 2
    assert data.GESER_S == 1
    assert data.BUANG_AWAL_S == 1
    assert data.N_MEL == 64
    assert data.N_FFT == 1024
    assert data.HOP == 320
    assert data.SEED == 2026
    assert split.SEED_SPLIT == 2026


def test_jumlah_jendela():
    audio = np.zeros(
        20 * data.SR,
        dtype=np.float32
    )

    hasil = data.potong(audio)

    assert hasil.shape == (18, 32000)


def test_posisi_jendela():
    audio = np.arange(
        20 * data.SR,
        dtype=np.float32
    )

    hasil = data.potong(audio)

    # Detik pertama dibuang.
    assert hasil[0, 0] == 16000

    # Jendela bergeser satu detik.
    assert hasil[1, 0] == 32000

    # Jendela terakhir berakhir pada detik ke-20.
    assert hasil[-1, -1] == 319999

    # Overlap satu detik.
    np.testing.assert_array_equal(
        hasil[0, 16000:],
        hasil[1, :16000]
    )


def test_audio_terlalu_pendek():
    audio = np.zeros(data.SR)

    hasil = data.potong(audio)

    assert hasil.shape == (0, 32000)


def test_bentuk_log_mel():
    audio = np.zeros(
        (1, 32000),
        dtype=np.float32
    )

    hasil = data.log_mel(audio)

    assert hasil.shape == (1, 64, 101)
    assert np.isfinite(hasil).all()


def test_jumlah_split_ulangan():
    latih, val, uji = data.bagi_ulangan(
        range(1, 13)
    )

    assert len(latih) == 7
    assert len(val) == 1
    assert len(uji) == 4


def test_split_beku():
    latih, val, uji = data.bagi_ulangan(
        range(1, 13)
    )

    assert set(uji) == {2, 7, 9, 10}
    assert set(val) == {1}

    assert set(latih) == {
        3, 4, 5, 6, 8, 11, 12
    }


def test_split_reproducible():
    hasil_1 = data.bagi_ulangan(range(1, 13))
    hasil_2 = data.bagi_ulangan(range(1, 13))

    assert hasil_1 == hasil_2


def test_tidak_ada_kebocoran():
    latih, val, uji = data.bagi_ulangan(
        range(1, 13)
    )

    assert not set(latih) & set(val)
    assert not set(latih) & set(uji)
    assert not set(val) & set(uji)

    assert (
        set(latih) | set(val) | set(uji)
    ) == set(range(1, 13))

    data.periksa_kebocoran(
        np.array(latih),
        np.array(val),
        np.array(uji)
    )


def test_deteksi_kebocoran():
    with pytest.raises(AssertionError):
        data.periksa_kebocoran(
            np.array([1, 2, 3]),
            np.array([3, 4]),
            np.array([7, 9])
        )


def test_label_jumlah_alat():
    assert data.label_dari_faktor(0, 0, 0) == 0
    assert data.label_dari_faktor(128, 0, 0) == 1
    assert data.label_dari_faktor(255, 200, 0) == 2
    assert data.label_dari_faktor(255, 200, 1) == 3


def test_lampu_bukan_target():
    assert data.label_dari_faktor(0, 0, 0, 255) == 0

    assert data.label_dari_faktor(128, 200, 1, 0) == \
        data.label_dari_faktor(128, 200, 1, 255)
