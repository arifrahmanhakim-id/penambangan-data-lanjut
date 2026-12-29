"""Keunikan gabungan kolom, derau Laplace, dan kebocoran keanggotaan data latih."""
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from data_mahasiswa import muat

F, d, hasil = muat(); n = len(d)
print("kolom yang diketahui orang luar                         unik   kelompok < 5")
K = []
for k, nama in (("Course", "program studi"), ("Age at enrollment", "+ usia masuk"), ("Gender", "+ jenis kelamin"), ("Marital status", "+ status perkawinan"), ("Previous qualification", "+ pendidikan sebelumnya")):
    K.append(k); s = d.groupby(K)["Gender"].transform("size"); print(f"{nama:<52} {(s == 1).mean():8.3f} {(s < 5).mean():14.3f}")
d["kelompok usia"] = np.digitize(d["Age at enrollment"], [20, 25, 35]); s = d.groupby(["Course", "kelompok usia", "Gender"])["Gender"].transform("size")
print(f"{'program studi, usia dalam 4 golongan, jenis kelamin':<52} {(s == 1).mean():8.3f} {(s < 5).mean():14.3f}")
a = np.random.default_rng(7)
print("\nmenghitung penerima beasiswa per program studi dengan derau Laplace")
asli = d.groupby("Course")["Scholarship holder"].sum().to_numpy()
print(f"program studi {len(asli)}, penerima per program {asli.min()} sampai {asli.max()}\nepsilon   galat mutlak rata-rata   galat relatif tengah")
for e in (0.1, 0.5, 1, 5):
    g = np.abs(a.laplace(0, 1 / e, (2000, len(asli)))); print(f"{e:<8} {g.mean():22.2f} {np.median(g / asli):22.3f}")
y = (hasil == "Dropout").to_numpy().astype(int); X = d.drop(columns=["Target", "kelompok usia"]).to_numpy(float); X = (X - X.mean(0)) / X.std(0)
A, B, ya, yb = train_test_split(X, y, test_size=0.5, random_state=7)
def dp_logistik(X, y, eps, putaran=40, klip=1.0, laju=0.5, delta=1e-5, b=None):
    """Turunan setiap orang dipotong, dijumlahkan, lalu diberi derau Gauss."""
    b = np.random.default_rng(7) if b is None else b; w = np.zeros(X.shape[1] + 1); Z = np.c_[np.ones(len(X)), X]
    rho = (np.sqrt(eps + np.log(1 / delta)) - np.sqrt(np.log(1 / delta))) ** 2; sigma = klip * np.sqrt(putaran / (2 * rho))
    for _ in range(putaran):
        g = Z * (1 / (1 + np.exp(-Z @ w)) - y)[:, None]; g *= np.minimum(1, klip / np.linalg.norm(g, axis=1, keepdims=True))
        w -= laju * 4 * (g.sum(0) + b.normal(0, sigma, len(w)) * (eps < 1e6)) / len(X)
    return w
def serangan(p_latih, p_uji):
    """Peluang pada label yang benar: apakah lebih tinggi untuk orang yang ikut dilatih?"""
    r = np.r_[np.where(ya == 1, p_latih, 1 - p_latih), np.where(yb == 1, p_uji, 1 - p_uji)]
    return roc_auc_score(np.r_[np.ones(len(ya)), np.zeros(len(yb))], r)
print("\nmodel                             ROC-AUC uji   ROC-AUC tebakan keanggotaan")
for nama, m in (("pohon dalam, tanpa penahan", LGBMClassifier(n_estimators=400, num_leaves=63, min_child_samples=5, random_state=7, n_jobs=2, verbose=-1)),
                ("pohon dangkal", LGBMClassifier(n_estimators=100, learning_rate=0.05, num_leaves=7, min_child_samples=50, random_state=7, n_jobs=2, verbose=-1)), ("regresi logistik", LogisticRegression(max_iter=2000))):
    m.fit(A, ya); p, q = m.predict_proba(A)[:, 1], m.predict_proba(B)[:, 1]; print(f"{nama:<33} {roc_auc_score(yb, q):10.3f} {serangan(p, q):22.3f}")
for e in (0.5, 2, 8):
    r = []
    for s in range(10):
        w = dp_logistik(A, ya, e, b=np.random.default_rng(s)); f = lambda X: 1 / (1 + np.exp(-np.c_[np.ones(len(X)), X] @ w)); r.append((roc_auc_score(yb, f(B)), serangan(f(A), f(B))))
    print(f"{f'logistik privat, epsilon {e}':<33} {np.mean(r, 0)[0]:10.3f} {np.mean(r, 0)[1]:22.3f}")
