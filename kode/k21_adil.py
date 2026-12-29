"""Audit model peringatan putus kuliah menurut jenis kelamin dan usia masuk."""
import sys
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from data_mahasiswa import muat

_, d, hasil = muat()
y = (hasil == "Dropout").to_numpy().astype(int)
X = d.drop(columns=["Target"]); X.columns = [f"k{i}" for i in range(X.shape[1])]
kolom = dict(zip(d.columns, X.columns))
lipat = StratifiedKFold(5, shuffle=True, random_state=7)
def ramal(X): return cross_val_predict(LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=30, random_state=7, n_jobs=2, verbose=-1), X, y, cv=lipat, method="predict_proba")[:, 1]
G = {"perempuan": (d["Gender"] == 0).to_numpy(), "laki-laki": (d["Gender"] == 1).to_numpy()}
def tabel(p, batas, G=G):
    r = {}
    for n, g in G.items():
        b = batas[n] if isinstance(batas, dict) else batas; a = p >= b
        r[n] = (g.sum(), y[g].mean(), a[g].mean(), a[g & (y == 1)].mean(), a[g & (y == 0)].mean(), y[g & a].mean(), roc_auc_score(y[g], p[g]))
        print(f"{n:<24} {r[n][0]:4d} {r[n][1]:7.3f} {r[n][2]:7.3f} {r[n][3]:9.3f} {r[n][4]:9.3f} {r[n][5]:8.3f} {r[n][6]:8.3f}")
    return r
KEPALA = ("kelompok                   n    ber-  diper-   tertang-   salah  presisi  ROC-AUC\n"
          "                              henti  ingati     kap    sasaran")
if __name__ == "__main__":
    p = ramal(X); ambang = np.quantile(p, 0.7)
    print(f"mahasiswa {len(y)}, berhenti {y.mean():.3f}, diperingati 30% teratas\n\n{KEPALA}"); tabel(p, ambang)
    U = {"usia masuk di bawah 21": (d["Age at enrollment"] < 21).to_numpy(), "usia masuk 21 sampai 29": d["Age at enrollment"].between(21, 29).to_numpy(), "usia masuk 30 ke atas": (d["Age at enrollment"] >= 30).to_numpy()}
    tabel(p, ambang, U)
    q = ramal(X.drop(columns=[kolom["Gender"]])); print("\nkolom jenis kelamin dibuang"); tabel(q, np.quantile(q, 0.7))
    sisa = X.drop(columns=[kolom["Gender"]]); g = G["laki-laki"].astype(int)
    s = cross_val_predict(LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=15, random_state=7, n_jobs=2, verbose=-1), sisa, g, cv=lipat, method="predict_proba")[:, 1]
    print(f"jenis kelamin ditebak dari kolom lain, ROC-AUC {roc_auc_score(g, s):.3f}")
    target = (p >= ambang)[y == 1].mean(); batas = {n: np.quantile(p[G[n] & (y == 1)], 1 - target) for n in G}
    print("\nambang dibuat berbeda agar bagian yang tertangkap sama"); tabel(p, batas)
    print("ambang: " + ", ".join(f"{n} {b:.3f}" for n, b in batas.items()) + f", semula {ambang:.3f}")
