"""Berapa lipatan yang cukup, dan apa yang didapat dari pengulangan."""
import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import KFold, RepeatedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from data_pasien import bagi_pasien, muat

X, y, pasien, d = muat()
latih, _, uji = bagi_pasien(X, y, pasien)
N, t = X.select_dtypes("number").to_numpy(float), y.to_numpy()
m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500))
acak = np.random.default_rng(7)
print("Setiap baris merangkum 100 contoh berisi 200 kunjungan. Galat = log loss.")
print("cara              perkiraan  sesungguhnya    bias  simpangan   ms per contoh")
contoh = [acak.choice(latih, 200, replace=False) for _ in range(100)]
nyata = np.array([log_loss(t[uji], m.fit(N[i], t[i]).predict_proba(N[uji])[:, 1]) for i in contoh])
def kira(i, cara):
    return np.mean([log_loss(t[i][u], m.fit(N[i][l], t[i][l]).predict_proba(N[i][u])[:, 1], labels=[0, 1]) for l, u in cara.split(i)])
class Sekali:
    def split(self, i):
        yield next(KFold(5, shuffle=True, random_state=1).split(i))
for nama, cara in (("sekali 80/20", Sekali()), ("2 lipatan", KFold(2, shuffle=True, random_state=1)), ("5 lipatan", KFold(5, shuffle=True, random_state=1)),
                   ("10 lipatan", KFold(10, shuffle=True, random_state=1)), ("5 lipatan x 5", RepeatedKFold(n_splits=5, n_repeats=5, random_state=1)), ("tinggalkan satu", KFold(200))):
    w = time.perf_counter(); h = np.array([kira(i, cara) for i in contoh]); w = (time.perf_counter() - w) * 10
    print(f"{nama:<17} {h.mean():9.3f} {nyata.mean():13.3f} {h.mean() - nyata.mean():+8.3f} {h.std():9.3f} {w:12.0f}")
