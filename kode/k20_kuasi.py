"""Rancangan tanpa pengundian: selisih dari selisih, batas nilai, instrumen, dan perancu tersembunyi."""
import numpy as np
a = np.random.default_rng(7)
def lurus(X, y): X = np.column_stack([np.ones(len(y)), X]); b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b; return b, np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * (e @ e) / (len(y) - X.shape[1]))
def dua_kota(beda=0.0, n=2000):
    """Program mulai pada bulan ke-7 di kota pertama; kedua kota memiliki tren naik 0,5 per bulan."""
    b = np.arange(1, 13); y1 = 40 + .5 * b + beda * b + 4 * (b >= 7) + a.normal(0, 8, (n, 12)); y0 = 50 + .5 * b + a.normal(0, 8, (n, 12)); return y1.mean(0), y0.mean(0)
print("selisih dari selisih, dampak sebenarnya 4\ntren kota          sesudah saja   sebelum-sesudah   selisih dari selisih   uji palsu")
for nama, g in (("sejajar", 0.0), ("tidak sejajar", .4)):
    y1, y0 = dua_kota(g); d = y1 - y0; print(f"{nama:<15} {d[6:].mean():14.2f} {y1[6:].mean() - y1[:6].mean():17.2f} {d[6:].mean() - d[:6].mean():21.2f} {d[3:6].mean() - d[:3].mean():20.2f}")
n = 20000; x = a.uniform(0, 100, n); t = (x < 50).astype(float); y = 20 + .6 * x + .003 * (x - 50) ** 2 + 5 * t + a.normal(0, 8, n)
print(f"\nbatas nilai 50, dampak sebenarnya 5\nselisih kedua kelompok {y[t == 1].mean() - y[t == 0].mean():.2f}\nlebar jendela   orang   taksiran   galat baku")
for h in (2, 5, 10, 25): k = np.abs(x - 50) < h; z = x[k] - 50; b, s = lurus(np.column_stack([t[k], z, z * t[k]]), y[k]); print(f"{h:13d} {k.sum():7d} {b[1]:10.2f} {s[1]:12.2f}")
u = a.normal(size=n); z = a.integers(0, 2, n).astype(float); ikut = (a.random(n) < 1 / (1 + np.exp(-(-1 + 1.5 * z + 1.2 * u)))).astype(float); y = 60 + 4 * ikut - 6 * u + a.normal(0, 5, n)
b1, b0 = y[z == 1].mean() - y[z == 0].mean(), ikut[z == 1].mean() - ikut[z == 0].mean()
print(f"\nundangan diundi, keikutsertaan bebas, dampak sebenarnya 4\npeserta lawan bukan peserta {y[ikut == 1].mean() - y[ikut == 0].mean():.2f}\nakibat undangan pada nilai {b1:.2f}, pada keikutsertaan {b0:.2f}, perbandingannya {b1 / b0:.2f}")
print("\nperancu tersembunyi, dampak sebenarnya 0\npengaruh pada ikut   pengaruh pada nilai   dampak semu")
for p, q in ((.5, 2), (1, 2), (1, 4), (2, 4)): u = a.normal(size=n); t = (a.random(n) < 1 / (1 + np.exp(-p * u))).astype(float); y = q * u + a.normal(0, 5, n); print(f"{p:18.1f} {q:21.1f} {y[t == 1].mean() - y[t == 0].mean():13.2f}")
awal = a.normal(50, 10, (2000, 1000)); t = np.tile([0, 1], 500); y = .8 * (awal - 50) + 50 + 1.0 * t + a.normal(0, 6, awal.shape); r = np.array([np.cov(p, q)[0, 1] / p.var() for p, q in zip(awal, y)]); w = y - r[:, None] * (awal - awal.mean(1, keepdims=True))
f = lambda y: y[:, t == 1].mean(1) - y[:, t == 0].mean(1); print("\nuji acak 1.000 orang, dampak sebenarnya 1   taksiran   simpangan   ditemukan"); [print(f"{n:<43} {f(v).mean():7.2f} {f(v).std():11.2f} {(np.abs(f(v)) / f(v).std() > 1.96).mean():11.2f}") for n, v in (("selisih rata-rata", y), ("dikoreksi nilai sebelum percobaan", w))]
