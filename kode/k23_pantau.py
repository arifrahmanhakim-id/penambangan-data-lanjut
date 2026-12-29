"""Pemantauan: tiga gangguan yang disimulasikan, dan pemeriksaan mana yang melihatnya."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from k23_latih import RUMAH, data

kartu = json.loads((RUMAH / "aktif.json").read_text(encoding="utf-8")); model = joblib.load(RUMAH / kartu["berkas"])
*_, U, yu, _ = data(); acuan = pd.DataFrame(kartu["contoh"]); a = np.random.default_rng(7)
def psi(p, q, k=5):
    """Pergeseran sebaran; batas golongan diambil dari data acuan."""
    t = np.unique(np.quantile(p, np.linspace(0, 1, k + 1)[1:-1])); f = lambda v: (np.bincount(np.searchsorted(t, v, side="right"), minlength=len(t) + 1) + 0.5) / (len(v) + 0.5 * (len(t) + 1))
    x, y = f(p), f(q); return ((y - x) * np.log(y / x)).sum()
def rusak(X, jenis):
    X = X.copy()
    if jenis == "skala nilai masuk berubah": X["nilai_masuk"] /= 10
    if jenis == "nilai semester 2 terisi nol": X.loc[a.random(len(X)) < 0.3, ["nilai_2", "lulus_2"]] = 0
    if jenis == "status biaya terbalik": X["biaya_lunas"] = 1 - X["biaya_lunas"]
    return X
print("keadaan                         PSI  pada kolom   di luar batas  diperingati    AP")
for jenis in ("normal", "skala nilai masuk berubah", "nilai semester 2 terisi nol", "status biaya terbalik"):
    X = rusak(U, jenis); s = {k: psi(acuan[k], X[k]) for k in kartu["kolom"]}; k = max(s, key=s.get)
    luar = np.mean([((X[c] < lo) | (X[c] > hi)).mean() for c, (lo, hi) in kartu["batas"].items()]); p = model.predict_proba(X)[:, 1]
    print(f"{jenis:<27} {s[k]:7.2f}  {k:<11} {luar:14.3f} {(p >= kartu['ambang']).mean():12.3f} {average_precision_score(yu, p):5.3f}")
