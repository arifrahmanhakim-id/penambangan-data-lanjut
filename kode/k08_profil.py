"""Memberi makna pada klaster mahasiswa, lalu memeriksanya dengan hasil studi yang tidak dipakai."""
import sys
import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from data_mahasiswa import muat

BANYAK = int(sys.argv[1]) if len(sys.argv) > 1 else 3
F, d, hasil = muat()
Z = StandardScaler().fit_transform(F)
L = KMeans(BANYAK, n_init=20, random_state=7).fit_predict(Z)
urut = pd.Series(F.lulus_1 + F.lulus_2).groupby(L).mean().sort_values().index
L = pd.Series(L).map({u: i + 1 for i, u in enumerate(urut)})
T = pd.DataFrame({"n": L.value_counts().sort_index(), "usia": d["Age at enrollment"].groupby(L).median(),
                  "masuk": F.nilai_masuk.groupby(L).mean().round(0), "lulus1": F.lulus_1.groupby(L).mean().round(2),
                  "lulus2": F.lulus_2.groupby(L).mean().round(2), "ujian1": F.ujian_1.groupby(L).mean().round(2),
                  "putus": (hasil == "Dropout").groupby(L).mean().round(2), "lulus": (hasil == "Graduate").groupby(L).mean().round(2),
                  "nunggak": (d["Tuition fees up to date"] == 0).groupby(L).mean().round(2)})
T.columns.name = "klaster"
print(T.to_string())
print(f"\nputus kuliah pada semua mahasiswa {(hasil == 'Dropout').mean():.2f}, menunggak {(d['Tuition fees up to date'] == 0).mean():.2f}")
g = GaussianMixture(BANYAK, n_init=10, reg_covar=1e-2, random_state=7).fit(Z)
P = g.predict_proba(Z).max(1)
print(f"GMM: mahasiswa dengan keanggotaan di bawah 0,8 {(P < 0.8).mean():.3f}, kesamaan dengan k-means {adjusted_rand_score(L, g.predict(Z)):.3f}")
for m in (30, 60, 120):
    h = HDBSCAN(min_cluster_size=m, copy=True).fit_predict(Z)
    print(f"HDBSCAN, klaster terkecil {m}: {h.max() + 1} klaster, tidak dikelompokkan {(h < 0).mean():.3f}, terbesar {max((h == k).mean() for k in range(h.max() + 1)) if h.max() >= 0 else 0:.3f}")
