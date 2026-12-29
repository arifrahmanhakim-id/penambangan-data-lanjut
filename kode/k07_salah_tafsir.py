"""Penjelasan model bukan penjelasan dunia, dan dapat berubah menurut benih acak."""
import numpy as np
from lightgbm import LGBMRegressor
from scipy.stats import spearmanr
from data_pasien import bagi_pasien, model, muat

# Dunia buatan: parah -> obat dan parah -> lama; obat justru memperpendek perawatan
a = np.random.default_rng(7); n = 20000
def dunia(obat=None):
    parah = a.normal(size=n)
    obat = 5 + 2 * parah + a.normal(size=n) if obat is None else np.full(n, float(obat))
    return obat, 6 + 2 * parah - 0.3 * obat + a.normal(size=n)
obat, lama = dunia()
m = LGBMRegressor(n_estimators=100, learning_rate=0.05, min_child_samples=100, verbose=-1, n_jobs=4).fit(obat[:, None], lama)
S = m.predict(obat[:, None], pred_contrib=True)[:, 0]
print("dunia buatan, pengaruh sebenarnya -0.30 hari per obat")
print(f"kemiringan nilai SHAP terhadap obat   {np.polyfit(obat, S, 1)[0]:+.2f}")
print(f"akibat menambah obat dari 5 menjadi 7 {dunia(7)[1].mean() - dunia(5)[1].mean():+.2f}")
print(f"perkiraan model untuk perubahan itu   {np.diff(m.predict(np.array([[5.0], [7.0]])))[0]:+.2f}")

X, y, pasien, d = muat()
latih, val, uji = bagi_pasien(X, y, pasien)
A, P = [], []
for benih in range(5):
    i = np.random.default_rng(benih).choice(latih, len(latih))
    m = model(random_state=benih).fit(X.iloc[i], y.iloc[i])
    A.append(m.predict_proba(X.iloc[uji[:3000]], pred_contrib=True)[:, :-1])
    P.append(m.predict_proba(X.iloc[uji[:3000]])[:, 1])
pas = [(i, j) for i in range(5) for j in range(i)]
print("\nlima model dari data latih yang diundi ulang")
print(f"korelasi peringkat peluang antarmodel      {np.mean([spearmanr(P[i], P[j])[0] for i, j in pas]):.3f}")
G = [np.abs(s).mean(0) for s in A]
print(f"korelasi peringkat kepentingan keseluruhan {np.mean([spearmanr(G[i], G[j])[0] for i, j in pas]):.3f}")
atas = [np.argsort(-np.abs(s), axis=1)[:, :3] for s in A]
print(f"alasan terbesar sama untuk satu pasien     {np.mean([(atas[i][:, 0] == atas[j][:, 0]).mean() for i, j in pas]):.3f}")
print(f"tiga alasan teratas sama persis            {np.mean([np.mean([set(u) == set(v) for u, v in zip(atas[i], atas[j])]) for i, j in pas]):.3f}")
