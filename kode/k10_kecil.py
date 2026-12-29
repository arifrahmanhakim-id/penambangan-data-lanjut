"""Pencilan menutupi dirinya sendiri, dan anomali setempat yang luput dari ukuran keseluruhan."""
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

x = np.array([10, 11, 9, 10, 12, 10, 60, 65.0])
z = (x - x.mean()) / x.std()
med = np.median(x); mad = np.median(np.abs(x - med))
print("data      ", x.astype(int))
print("skor z    ", z.round(1))
print("skor kokoh", (0.6745 * (x - med) / mad).round(1), f"median {med:.1f}, MAD {mad:.1f}")

a = np.random.default_rng(7)
X = np.r_[a.normal([0, 0], 0.1, (300, 2)), a.normal([5, 5], 1.0, (300, 2)), [[0.9, 0.9]], [[12, -4]]]
hutan = -IsolationForest(n_estimators=300, random_state=7).fit(X).score_samples(X)
lof = -LocalOutlierFactor(n_neighbors=20).fit(X).negative_outlier_factor_
jauh = np.sqrt((((X - X.mean(0)) / X.std(0)) ** 2).sum(1))
print("\nperingkat dari 602 titik (1 = paling aneh)")
print("titik                       jarak ke pusat   Isolation Forest   LOF")
for nama, i in (("dekat klaster padat", 600), ("jauh dari semuanya", 601)):
    print(f"{nama:<28} {1 + (jauh > jauh[i]).sum():13d} {1 + (hutan > hutan[i]).sum():18d} {1 + (lof > lof[i]).sum():5d}")
