"""Kegoyahan ukuran ketika data uji kecil."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from data_pasien import bagi_pasien, model, muat

X, y, pasien, d = muat()
latih, _, uji = bagi_pasien(X, y, pasien)
p = model().fit(X.iloc[latih], y.iloc[latih]).predict_proba(X.iloc[uji])[:, 1]
yu, acak = y.iloc[uji].to_numpy(), np.random.default_rng(7)
print("baris uji   kejadian   ROC-AUC rata-rata   rentang 95% dari 500 undian")
for n in (200, 500, 1000, 2000, 5000, 10000):
    h = []
    while len(h) < 500:
        i = acak.choice(len(yu), n, replace=False)
        if yu[i].any(): h.append(roc_auc_score(yu[i], p[i]))
    a, b = np.quantile(h, (0.025, 0.975))
    print(f"{n:9d} {n * yu.mean():10.0f} {np.mean(h):19.3f}   {a:.3f} sampai {b:.3f}")

N = X.select_dtypes("number").to_numpy()
i = acak.choice(len(y), 600, replace=False)
A, b = N[i], y.iloc[i].to_numpy()
print(f"\ncontoh kecil {len(b)} baris, {b.sum()} kejadian; kejadian di setiap lipatan")
for nama, cara in (("acak", KFold(10, shuffle=True, random_state=3)), ("berstrata", StratifiedKFold(10, shuffle=True, random_state=3))):
    print(f"{nama:<10}", *[f"{b[u].sum():3d}" for _, u in cara.split(A, b)])
m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
print("\n                 simpangan ROC-AUC antar 200 pengulangan")
for nama, K in (("acak", KFold), ("berstrata", StratifiedKFold)):
    h = []
    for r in range(200):
        q = [roc_auc_score(b[u], m.fit(A[l], b[l]).decision_function(A[u])) for l, u in K(10, shuffle=True, random_state=r).split(A, b) if b[u].any()]
        h.append(np.mean(q))
    print(f"{nama:<16} {np.std(h):.4f}")
