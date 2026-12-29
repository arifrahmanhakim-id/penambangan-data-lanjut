"""Membandingkan model sederhana dan boosting pada ukuran data yang berbeda."""
import numpy as np
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from data_pasien import bagi_pasien, model, muat

X, y, pasien, d = muat()
latih, val, uji = bagi_pasien(X, y, pasien)
K = list(X.select_dtypes("category").columns)
N = [k for k in X.columns if k not in K]
acak = np.random.default_rng(7)
print("baris latih   ulangan   regresi logistik   LightGBM   menang LightGBM")
for n, ulang in ((500, 10), (2000, 10), (8000, 5), (30000, 3), (len(latih), 1)):
    A = []
    for _ in range(ulang):
        i = acak.choice(latih, n, replace=False)
        ubah = make_column_transformer((OneHotEncoder(handle_unknown="ignore", min_frequency=5), K), (StandardScaler(), N))
        lin = make_pipeline(ubah, LogisticRegression(C=0.1 if n > 5000 else 0.01, max_iter=1000))
        A.append([roc_auc_score(y.iloc[uji], m.fit(X.iloc[i], y.iloc[i]).predict_proba(X.iloc[uji])[:, 1])
                  for m in (lin, model(n_estimators=50 if n < 5000 else 250, min_child_samples=20 if n < 5000 else 80))])
    A = np.array(A)
    print(f"{n:11d} {ulang:9d} {A[:, 0].mean():18.3f} {A[:, 1].mean():10.3f} {(A[:, 1] > A[:, 0]).sum():10d} dari {ulang}", flush=True)
