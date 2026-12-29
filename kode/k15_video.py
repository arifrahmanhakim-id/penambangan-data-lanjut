"""Menghitung kendaraan pada video simulasi dengan memisahkan benda bergerak dari latarnya."""
import numpy as np
from scipy.ndimage import binary_opening, gaussian_filter, label
TINGGI, LEBAR, BINGKAI, GARIS = 60, 100, 1500, 50
def video(benih=7, cahaya=True):
    """Benda persegi melaju di dua jalur; cahaya berubah perlahan dan ada bayangan awan sesekali."""
    a = np.random.default_rng(benih); L = gaussian_filter(a.normal(size=(TINGGI, LEBAR)), 2) * 60 + 110; V, benda = np.empty((BINGKAI, TINGGI, LEBAR), np.float32), []
    for j, (y, arah) in enumerate(((18, 1), (38, -1))):
        t = 20
        while t < BINGKAI - 160: benda.append((t, y, arah, a.uniform(.9, 1.6), int(a.integers(8, 15)), a.choice([-1, 1]) * a.uniform(22, 60))); t += int(a.integers(25, 90))
    lintas = [int(t + (GARIS + p / 2) / v) for t, _, _, v, p, _ in benda]
    for t in range(BINGKAI):
        g = L.copy()
        for m, y, arah, v, p, c in benda:
            x = (t - m) * v - p
            if t >= m and x < LEBAR: k = x if arah > 0 else LEBAR - x - p; g[y:y + 8, max(int(k), 0):max(int(k + p), 0)] = L.mean() + c
        if cahaya: g = g + 25 * np.sin(2 * np.pi * t / BINGKAI) + (18 if 600 < t < 640 else 0)
        V[t] = g + a.normal(size=g.shape) * 5
    return V, lintas
def topeng(V, cara, batas=16, laju=0.02):
    if cara == "selisih bingkai": yield from (np.abs(V[t] - V[max(t - 1, 0)]) > batas for t in range(len(V))); return
    B = np.median(V[:60], 0) if cara == "latar tetap" else V[0].copy()
    for f in V:
        g = f - B
        if cara == "latar menyesuaikan, cahaya disamakan": g = g - np.median(g)
        M = np.abs(g) > batas; yield M
        if cara != "latar tetap": B += np.where(M, laju / 20, laju) * (g if "disamakan" not in cara else f - B)
def hitung(V, cara):
    """Saat garis tengah mulai terisi pada setiap jalur."""
    saat, isi, kosong = [], [False, False], [99, 99]
    for t, M in enumerate(topeng(V, cara)):
        M = binary_opening(M, np.ones((3, 3)))
        for j, y in enumerate((18, 38)):
            penuh = M[y:y + 8, GARIS - 1:GARIS + 2].mean() > .5
            if penuh and not isi[j] and kosong[j] > 3: saat.append(t)
            kosong[j] = 0 if penuh else kosong[j] + 1; isi[j] = penuh
    return saat
def cocok(saat, nyata, tol=12):
    sisa, k = sorted(nyata), 0
    for s in saat:
        c = [n for n in sisa if abs(n - s) <= tol]
        if c: sisa.remove(min(c, key=lambda n: abs(n - s))); k += 1
    return k
for judul, cahaya in (("cahaya tetap", False), ("cahaya berubah", True)):
    V, nyata = video(cahaya=cahaya); print(f"{judul}: kendaraan sebenarnya {len(nyata)}\ncara                                    terhitung   benar   presisi   recall")
    for c in ("selisih bingkai", "latar tetap", "latar menyesuaikan", "latar menyesuaikan, cahaya disamakan"):
        s = hitung(V, c); k = cocok(s, nyata); print(f"{c:<39} {len(s):9d} {k:7d} {k / max(len(s), 1):9.2f} {k / len(nyata):8.2f}")
    print()
