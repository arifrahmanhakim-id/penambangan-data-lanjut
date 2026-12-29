"""Ambang dari teori nilai ekstrem, jumlah kumulatif, dan ukuran yang menipu."""
import numpy as np
from scipy.stats import genpareto
from sklearn.metrics import f1_score
from data_kompresor import bagi

w, X, label, latih, batas, uji, nama = bagi()
s = np.load("../data/skor_kompresor.npz")["PCA_galat_susun_ulang"]
minggu = (uji & (label == 0)).sum() / 2016

def ambang_ekor(x, sasaran, mulai=0.95):
    """Ekor di atas u dicocokkan dengan sebaran Pareto umum."""
    u = np.quantile(x, mulai)
    lebih = x[x > u] - u
    bentuk, _, skala = genpareto.fit(lebih, floc=0)
    return u + genpareto.ppf(1 - sasaran / (len(lebih) / len(x)), bentuk, 0, skala)

print("               kuantil data                       ekor yang dicocokkan\npeluang palsu   ambang  gangguan  palsu/minggu   ambang  gangguan  palsu/minggu")
for p in (0.005, 0.001, 0.0002):
    baris = f"{p:<13}"
    for b in (np.quantile(s[batas], 1 - p), ambang_ekor(s[batas], p)):
        kena = sum((s[label == i] > b).any() for i in range(1, 5))
        palsu = ((s > b) & uji & (label == 0)).sum() / minggu
        baris += f" {b:8.2f} {kena:9d} {palsu:13.1f}"
    print(baris)

def kusum(x, k=0.5, h=4.77):
    """Kejadian pertama ketika simpangan yang terkumpul melewati h."""
    atas = bawah = 0.0
    for t, v in enumerate(x, 1):
        atas, bawah = max(0, atas + v - k), max(0, bawah - v - k)
        if max(atas, bawah) > h: return t
    return len(x)

a = np.random.default_rng(7)
print("\njendela sampai alarm\npergeseran rata-rata   batas 3 simpangan baku   jumlah kumulatif")
for geser in (0, 0.5, 1, 2, 4):
    D = a.normal(geser, 1, (400, 4000))
    satu = [np.argmax(np.abs(x) > 3) + 1 if (np.abs(x) > 3).any() else 4000 for x in D]
    print(f"{geser:<22} {np.mean(satu):22.1f} {np.mean([kusum(x) for x in D]):18.1f}")

def sesuaikan(tanda, y):
    """Satu tanda di dalam gangguan membuat seluruh gangguan dianggap tertangkap."""
    t = tanda.copy()
    for i in np.unique(y[y > 0]):
        if t[y == i].any(): t[y == i] = True
    return t

y = label[uji]; acak = a.random(len(y)) > 0.99; pca = s[uji] > np.quantile(s[batas], 0.995)
print("\npendeteksi             F1 per jendela   F1 setelah penyesuaian")
for n, t in (("menandai 1% secara acak", acak), ("PCA, galat susun ulang", pca)):
    print(f"{n:<24} {f1_score(y > 0, t):12.3f} {f1_score(y > 0, sesuaikan(t, y)):24.3f}")
