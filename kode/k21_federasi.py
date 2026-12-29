"""Setiap program studi menyimpan datanya sendiri; hanya bobot model yang dikirim."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from data_mahasiswa import muat

_, d, hasil = muat(); y = (hasil == "Dropout").to_numpy().astype(int); prodi = d["Course"].to_numpy()
X = d.drop(columns=["Target", "Course"]).to_numpy(float); X = np.c_[np.ones(len(X)), (X - X.mean(0)) / X.std(0)]
i, j = train_test_split(np.arange(len(y)), test_size=0.3, random_state=7, stratify=prodi)
sig = lambda z: 1 / (1 + np.exp(-z))
def langkah(w, X, y, banyak, laju=0.1, lam=1e-3):
    for _ in range(banyak): w = w - laju * (X.T @ (sig(X @ w) - y) / len(y) + lam * w)
    return w
def fedavg(putaran, lokal):
    """Rata-rata bobot, ditimbang menurut banyaknya data setiap program studi."""
    w = np.zeros(X.shape[1])
    for _ in range(putaran):
        W, n = zip(*[(langkah(w, X[k], y[k], lokal), len(k)) for k in klien]); w = np.average(W, axis=0, weights=n)
    return w
klien = [i[prodi[i] == c] for c in np.unique(prodi)]
print(f"program studi {len(klien)}, data latih per program {min(map(len, klien))} sampai {max(map(len, klien))}")
print("\ncara melatih                      putaran kirim   ROC-AUC")
p = np.zeros(len(y))
for c, k in zip(np.unique(prodi), klien):
    u = j[prodi[j] == c]; p[u] = LogisticRegression(max_iter=2000).fit(X[k], y[k]).predict_proba(X[u])[:, 1] if len(np.unique(y[k])) > 1 else y[k].mean()
print(f"{'sendiri-sendiri':<34} {0:12d} {roc_auc_score(y[j], p[j]):10.3f}")
for r, l in ((5, 1), (5, 20), (50, 20)):
    print(f"{f'federasi, {l} langkah lokal':<34} {r:12d} {roc_auc_score(y[j], X[j] @ fedavg(r, l)):10.3f}")
print(f"{'data digabung':<34} {'-':>12} {roc_auc_score(y[j], LogisticRegression(max_iter=2000).fit(X[i], y[i]).predict_proba(X[j])[:, 1]):10.3f}")
