"""Mencari hubungan di antara seribu kolom yang seluruhnya acak."""
import numpy as np
from scipy.stats import false_discovery_control, pearsonr

acak = np.random.default_rng(7)
target = acak.normal(size=200)
kolom = acak.normal(size=(200, 1000))
hasil = [pearsonr(kolom[:, j], target) for j in range(1000)]
r = np.array([h.statistic for h in hasil])
p = np.array([h.pvalue for h in hasil])
print("kolom diuji", len(p))
print("p < 0.05               ", (p < 0.05).sum())
print("p < 0.05 / 1000        ", (p < 0.05 / 1000).sum())
print("Benjamini-Hochberg 5%  ", (false_discovery_control(p) < 0.05).sum())
j = np.argmax(abs(r))
baru = pearsonr(acak.normal(size=200), acak.normal(size=200)).statistic
print(f"korelasi terkuat {r[j]:.3f}, p = {p[j]:.4f}")
print(f"kolom yang sama pada 200 baris baru {baru:.3f}")
