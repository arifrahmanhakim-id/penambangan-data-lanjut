"""Program pendampingan simulasi: dampak sebenarnya diketahui, sehingga setiap cara dapat dinilai."""
import sys
import numpy as np
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict

N = 6000
def dunia(benih, acak=False):
    """Nilai awal rendah membuat orang lebih mungkin ikut; dampaknya terbesar bagi yang tertinggal."""
    a = np.random.default_rng(benih)
    awal, jarak, dorongan = a.normal(0, 1, N), a.exponential(1, N), a.normal(0, 1, N)
    X = np.column_stack([awal, jarak, a.normal(0, 1, (N, 3))])
    p = np.full(N, 0.5) if acak else 1 / (1 + np.exp(1.2 * awal + 0.8 * np.maximum(jarak - 1, 0) - 0.4 - 0.5 * X[:, 2]))
    ikut = (a.random(N) < p).astype(int)
    dampak = np.clip(4 - 3 * awal, 0, 10)                                 # rata-ratanya sekitar 4 angka
    nilai = 60 + 8 * awal - 3 * np.sqrt(jarak) + 3 * awal ** 2 * (awal > 0) + 2 * X[:, 2] + dampak * ikut + a.normal(0, 6, N)
    hadir = 10 + 0.4 * nilai + 6 * ikut + a.normal(0, 2, N)               # akibat dari program, bukan penyebab
    return X, ikut, nilai, dampak, hadir
pohon = dict(n_estimators=100, learning_rate=0.05, num_leaves=15, min_child_samples=50, random_state=7, n_jobs=2, verbose=-1)
lipat = KFold(5, shuffle=True, random_state=7)
def selisih(X, t, y): return y[t == 1].mean() - y[t == 0].mean()
def regresi(X, t, y): return LinearRegression().fit(np.c_[t, X], y).coef_[0]
def dml(X, t, y):
    """Sisa hasil diregresikan pada sisa perlakuan, dengan pembagian silang."""
    ry = y - cross_val_predict(LGBMRegressor(**pohon), X, y, cv=lipat)
    rt = t - cross_val_predict(LGBMClassifier(**pohon), X, t, cv=lipat, method="predict_proba")[:, 1]
    return (rt @ ry) / (rt @ rt)
def aipw(X, t, y, rinci=False):
    """Taksiran kokoh ganda: model hasil, dikoreksi dengan peluang ikut."""
    m = np.zeros((N, 2)); e = cross_val_predict(LGBMClassifier(**pohon), X, t, cv=lipat, method="predict_proba")[:, 1].clip(0.03, 0.97)
    for a, b in lipat.split(X):
        for k in (0, 1): m[b, k] = LGBMRegressor(**pohon).fit(X[a][t[a] == k], y[a][t[a] == k]).predict(X[b])
    s = m[:, 1] - m[:, 0] + t * (y - m[:, 1]) / e - (1 - t) * (y - m[:, 0]) / (1 - e)
    return s if rinci else s.mean()
if __name__ == "__main__":
    ulang = 10; H = {}
    for b in range(ulang):
        X, t, y, d, hadir = dunia(b); Xa, ta, ya, da, _ = dunia(b, acak=True); benar = d.mean()
        for k, v in (("selisih rata-rata", selisih(X, t, y)), ("regresi linear", regresi(X, t, y)), ("regresi linear + kehadiran", regresi(np.c_[X, hadir], t, y)),
                     ("tanpa kolom nilai awal, AIPW", aipw(X[:, 1:], t, y)), ("double machine learning", dml(X, t, y)), ("AIPW", aipw(X, t, y)), ("uji acak, selisih rata-rata", selisih(Xa, ta, ya) - da.mean() + benar)):
            H.setdefault(k, []).append(v - benar)
    X, t, y, d, _ = dunia(0)
    print(f"peserta {t.sum()} dari {N}, nilai awal peserta {X[t == 1, 0].mean():.2f}, bukan peserta {X[t == 0, 0].mean():.2f}")
    print(f"dampak rata-rata sebenarnya {d.mean():.2f}, bagi peserta {d[t == 1].mean():.2f}\n")
    print(f"cara menaksir ({ulang} data simulasi)       taksiran   bias   simpangan")
    for k, v in H.items(): print(f"{k:<38} {d.mean() + np.mean(v):9.2f} {np.mean(v):7.2f} {np.std(v):10.2f}")
