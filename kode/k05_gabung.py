"""Menggabungkan model yang berbeda jenis: rata-rata, suara terbanyak, dan stacking."""
import numpy as np
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from data_pasien import bagi_pasien, model, muat

X, y, pasien, d = muat(); latih, val, uji = bagi_pasien(X, y, pasien)
latih = np.concatenate([latih, val])
K = list(X.select_dtypes("category").columns); N = [k for k in X.columns if k not in K]
satu = lambda: make_column_transformer((OneHotEncoder(handle_unknown="ignore", min_frequency=50), K), (StandardScaler(), N))
kode = lambda: make_column_transformer((OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), K), remainder="passthrough")
M = {"Regresi logistik": lambda: make_pipeline(satu(), LogisticRegression(C=0.05, max_iter=1000)),
     "Naive Bayes": lambda: make_pipeline(satu(), BernoulliNB()),
     "Tetangga terdekat": lambda: make_pipeline(satu(), KNeighborsClassifier(200, n_jobs=4)),
     "Random forest": lambda: make_pipeline(kode(), RandomForestClassifier(200, min_samples_leaf=20, n_jobs=4, random_state=7)),
     "LightGBM": model}
O, U = np.zeros((len(latih), len(M))), np.zeros((len(uji), len(M)))
A, a, g, B, b = X.iloc[latih], y.iloc[latih].to_numpy(), pasien.iloc[latih], X.iloc[uji], y.iloc[uji].to_numpy()
for j, buat in enumerate(M.values()):
    for l, u in GroupKFold(5, shuffle=True, random_state=7).split(A, a, g):
        O[u, j] = buat().fit(A.iloc[l], a[l]).predict_proba(A.iloc[u])[:, 1]
    U[:, j] = buat().fit(A, a).predict_proba(B)[:, 1]
np.savez_compressed("../data/gabung.npz", O=O, U=U, a=a, b=b)
z = lambda P: np.log(np.clip(P, 1e-4, 1 - 1e-4) / (1 - np.clip(P, 1e-4, 1 - 1e-4)))
s = LogisticRegression(C=1).fit(z(O), a)
cetak = lambda n, p: print(f"{n:<26} {roc_auc_score(b, p):8.3f} {average_precision_score(b, p):7.3f}")
print("model                       ROC-AUC      AP")
for j, n in enumerate(M): cetak(n, U[:, j])
print(); batas = np.quantile(O, 0.9, axis=0)
cetak("suara 10% teratas", (U >= batas).mean(1)); cetak("rata-rata peluang", U.mean(1))
cetak("rata-rata peringkat", np.argsort(np.argsort(U, 0), 0).mean(1)); cetak("rata-rata tanpa dua lemah", U[:, [0, 3, 4]].mean(1)); cetak("stacking", s.predict_proba(z(U))[:, 1])
print("\nbobot stacking"); [print(f"{n:<20} {w:6.2f}") for n, w in zip(M, s.coef_[0])]
C = np.corrcoef(z(U).T); print("\nkorelasi antartebakan"); [print(f"{n:<20}", *[f"{v:6.2f}" for v in r]) for n, r in zip(M, C)]
i = np.random.default_rng(7); q = pasien.iloc[uji].to_numpy(); kel = [np.flatnonzero(q == v) for v in np.unique(q)]; h = []
S = s.predict_proba(z(U))[:, 1]
for _ in range(300):
    t = np.concatenate([kel[v] for v in i.integers(0, len(kel), len(kel))]); h.append(roc_auc_score(b[t], S[t]) - roc_auc_score(b[t], U[t, 4]))
print(f"\nselisih stacking terhadap LightGBM {np.mean(h):+.4f}, selang 95% {np.quantile(h, .025):+.4f} sampai {np.quantile(h, .975):+.4f}")
