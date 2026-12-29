"""Menguji apakah selisih dua model lebih besar daripada kebetulan."""
import numpy as np
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from data_pasien import bagi_pasien, model, muat

X, y, pasien, d = muat()
latih, kal, uji = bagi_pasien(X, y, pasien)
K = list(X.select_dtypes("category").columns)
N = [k for k in X.columns if k not in K]
ubah = make_column_transformer((OneHotEncoder(handle_unknown="ignore", min_frequency=50), K),
                               (StandardScaler(), N))
logistik = make_pipeline(ubah, LogisticRegression(C=0.1, max_iter=1000))
yu, gu = y.iloc[uji].to_numpy(), pasien.iloc[uji].to_numpy()
P = {}
for nama, m in (("Regresi logistik", logistik), ("LightGBM", model()),
                ("LightGBM benih lain", model(random_state=99))):
    P[nama] = m.fit(X.iloc[latih], y.iloc[latih]).predict_proba(X.iloc[uji])[:, 1]

# Bootstrap berpasangan, pasien yang diundi, bukan kunjungan
acak = np.random.default_rng(7)
unik, letak = np.unique(gu, return_inverse=True)
baris = np.split(np.argsort(letak, kind="stable"), np.cumsum(np.bincount(letak))[:-1])
undian = [np.concatenate([baris[j] for j in acak.integers(0, len(unik), len(unik))])
          for _ in range(1000)]
A = {n: np.array([roc_auc_score(yu[i], p[i]) for i in undian]) for n, p in P.items()}
print(f"pasien uji {len(unik)}, undian {len(undian)}")
print("model                ROC-AUC   selang 95%")
for n, p in P.items():
    a, b = np.percentile(A[n], [2.5, 97.5])
    print(f"{n:<20} {roc_auc_score(yu, p):7.3f}   {a:.3f} sampai {b:.3f}")
print("\nselisih terhadap LightGBM")
for n in ("Regresi logistik", "LightGBM benih lain"):
    s = A["LightGBM"] - A[n]
    a, b = np.percentile(s, [2.5, 97.5])
    titik = roc_auc_score(yu, P["LightGBM"]) - roc_auc_score(yu, P[n])
    print(f"{n:<20} {titik:+.4f}   {a:+.4f} sampai {b:+.4f}")
