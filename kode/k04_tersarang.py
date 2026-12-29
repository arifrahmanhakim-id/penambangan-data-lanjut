"""Bias pemilihan model dan validasi silang tersarang."""
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

acak = np.random.default_rng(7)
def calon(a, n):
    """n susunan model yang berbeda, masing-masing hanya melihat tiga kolom acak."""
    return [(a.choice(20, 3, replace=False), SVC(C=10 ** a.uniform(-1, 2), gamma=10 ** a.uniform(-2, 1)) if a.random() < 0.5
             else KNeighborsClassifier(int(a.integers(1, 16)))) for _ in range(n)]
def skor(X, y, c, benih):
    k, m = c
    return np.mean([accuracy_score(y[u], m.fit(X[l][:, k], y[l]).predict(X[u][:, k])) for l, u in KFold(5, shuffle=True, random_state=benih).split(X)])
print("Sasaran diundi seperti melempar koin, sehingga ketelitian sesungguhnya 0.5.")
print("susunan dicoba   dilaporkan dari pemenang   tersarang")
for n in (1, 5, 20, 60):
    biasa, sarang = [], []
    for r in range(20):
        X, y = acak.normal(size=(80, 20)), acak.integers(0, 2, 80)
        C = calon(acak, n)
        biasa.append(max(skor(X, y, c, r) for c in C))
        h = []
        for l, u in KFold(5, shuffle=True, random_state=100 + r).split(X):
            k, m = max(C, key=lambda c: skor(X[l], y[l], c, r))
            h.append(accuracy_score(y[u], m.fit(X[l][:, k], y[l]).predict(X[u][:, k])))
        sarang.append(np.mean(h))
    print(f"{n:14d} {np.mean(biasa):26.3f} {np.mean(sarang):11.3f}")
