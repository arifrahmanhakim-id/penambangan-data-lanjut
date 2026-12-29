"""Menyandikan ratusan kode diagnosis tanpa membocorkan sasaran."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from data_pasien import bagi_pasien, muat

X, y, pasien, d = muat()
latih, _, uji = bagi_pasien(X, y, pasien)
K = d[["diag_1", "diag_2", "diag_3"]].fillna("kosong").astype(str)
K["gabung"] = K.diag_1 + "|" + K.diag_2           # sangat banyak kategori
Kl, Ku, yl, yu = K.iloc[latih], K.iloc[uji], y.iloc[latih], y.iloc[uji]
print("banyak kategori pada data latih", {k: Kl[k].nunique() for k in K})
print("kategori gabung yang hanya muncul sekali", round((Kl.gabung.value_counts() == 1).mean(), 3))

def sandi(asal, y, tujuan, m):
    """Rata-rata sasaran per kategori, ditarik ke rata-rata umum dengan bobot m."""
    umum = y.mean()
    s = y.groupby(asal).agg(["sum", "count"])
    return tujuan.map((s["sum"] + m * umum) / (s["count"] + m)).fillna(umum)

def silang(kolom, m):
    """Setiap baris latih disandikan dari lipatan yang tidak memuat pasien itu."""
    h = pd.Series(0.0, index=kolom.index)
    for a, b in GroupKFold(5).split(kolom, yl, pasien.iloc[latih]):
        h.iloc[b] = sandi(kolom.iloc[a], yl.iloc[a], kolom.iloc[b], m)
    return h

def nilai(A, B):
    m = LogisticRegression(C=0.1, max_iter=2000).fit(A, yl)
    return roc_auc_score(yl, m.predict_proba(A)[:, 1]), roc_auc_score(yu, m.predict_proba(B)[:, 1]), A.shape[1]

kolom = list(K)
T = {}
e = OneHotEncoder(handle_unknown="ignore").fit(Kl)
T["satu kolom per kategori"] = nilai(e.transform(Kl), e.transform(Ku))
h = FeatureHasher(1024, input_type="string")
ubah = lambda Z: h.transform([[f"{k}={v}" for k, v in zip(kolom, r)] for r in Z.to_numpy()])
T["hashing 1024 kolom"] = nilai(ubah(Kl), ubah(Ku))
for nama, m, aman in (("rata-rata sasaran, langsung", 0, False), ("rata-rata sasaran, ditarik m=50", 50, False),
                      ("rata-rata sasaran, silang m=50", 50, True)):
    A = pd.DataFrame({k: silang(Kl[k], m) if aman else sandi(Kl[k], yl, Kl[k], m) for k in kolom})
    B = pd.DataFrame({k: sandi(Kl[k], yl, Ku[k], m) for k in kolom})
    s = StandardScaler().fit(A)
    T[nama] = nilai(s.transform(A), s.transform(B))
print("\npenyandian                        kolom  AUC latih  AUC uji")
for n, (a, b, c) in T.items():
    print(f"{n:<33} {c:5d} {a:10.3f} {b:8.3f}")
