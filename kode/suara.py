"""Pengolahan suara dari nol: spektrogram, pita mel, dan MFCC; juga pemuat ESC-10 (CC BY)."""
from pathlib import Path
from urllib.request import urlretrieve
import numpy as np
import pandas as pd
from scipy.fft import dct
from scipy.io import wavfile
from scipy.signal import resample_poly
FOLDER = Path(__file__).resolve().parents[1] / "data" / "unduhan" / "esc"      # esc10.csv dan folder esc10/ dari arsip ESC-50
ALAMAT = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/"
LAJU = 16000

def muat():
    """400 rekaman lima detik pada 16 kHz beserta tabel keterangannya."""
    d = pd.read_csv(FOLDER / "esc10.csv"); X = []
    for f in d.filename:
        if not (FOLDER / "esc10" / f).exists():
            (FOLDER / "esc10").mkdir(exist_ok=True); urlretrieve(ALAMAT + f, FOLDER / "esc10" / f)
        r, x = wavfile.read(FOLDER / "esc10" / f); X.append(resample_poly(x / 32768, 160, 441)[:LAJU * 5])
    return np.array(X, np.float32), d

def spektrum(x, jendela=400, geser=160, n=512):
    """Kuadrat besar transformasi Fourier pada setiap jendela Hann; baris = waktu."""
    i = np.arange(0, x.shape[-1] - jendela + 1, geser)[:, None] + np.arange(jendela)
    return np.abs(np.fft.rfft(x[..., i] * np.hanning(jendela), n)) ** 2 / n

def ke_mel(f): return 2595 * np.log10(1 + f / 700)
def ke_hertz(m): return 700 * (10 ** (m / 2595) - 1)
def pita(banyak=40, n=512, laju=LAJU, bawah=50):
    """Saringan segitiga yang lebarnya seragam pada skala mel."""
    t = ke_hertz(np.linspace(ke_mel(bawah), ke_mel(laju / 2), banyak + 2)); f = np.fft.rfftfreq(n, 1 / laju)
    return np.array([np.clip(np.minimum((f - a) / (b - a), (c - f) / (c - b)), 0, None) for a, b, c in zip(t, t[1:], t[2:])])

def logmel(x, **k): return np.log(spektrum(x, **k) @ pita().T + 1e-6)
def mfcc(x, banyak=20, **k): return dct(logmel(x, **k), norm="ortho")[..., :banyak]
def ringkas(x):
    """Rata-rata, simpangan, dan perubahan 20 koefisien: 60 angka per rekaman."""
    c = mfcc(x)
    gerak = np.abs(np.diff(c, axis=-2)).mean(-2)
    return np.concatenate([c.mean(-2), c.std(-2), gerak], -1)
