"""Grafik pengaruh, penjelasan setempat dengan model garis lurus, dan pohon peniru."""
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeRegressor
from data_pasien import bagi_pasien, model, muat

a = np.random.default_rng(7); n = 4000                # dua kolom sangat berkaitan, y = x1 + 4 x2^2
x1 = a.random(n); x2 = x1 + a.normal(0, .05, n); D = np.column_stack([x1, x2]); y = x1 + 4 * x2 ** 2 + a.normal(0, .1, n)
m = LGBMRegressor(n_estimators=300, learning_rate=.05, min_child_samples=20, verbose=-1, n_jobs=2, random_state=7).fit(D, y)
def pdp(j, v):
    E = D.copy(); E[:, j] = v; return m.predict(E).mean()
def ale(j, tepi):
    naik = [0.0]
    for lo, hi in zip(tepi, tepi[1:]):
        B = D[(D[:, j] > lo) & (D[:, j] <= hi)]; A, C = B.copy(), B.copy(); A[:, j], C[:, j] = lo, hi; naik.append((m.predict(C) - m.predict(A)).mean())
    return np.cumsum(naik)
tepi = np.quantile(x1, np.linspace(.02, .98, 21)); s = tepi[-1] - tepi[0]
print(f"kenaikan akibat kolom 1 dari {tepi[0]:.2f} ke {tepi[-1]:.2f}\nsebenarnya {s:.2f}, ketergantungan parsial {pdp(0, tepi[-1]) - pdp(0, tepi[0]):.2f}, pengaruh terakumulasi {ale(0, tepi)[-1]:.2f}")
print(f"kolom 2: sebenarnya {4 * (tepi[-1] ** 2 - tepi[0] ** 2):.2f}, ketergantungan parsial {pdp(1, tepi[-1]) - pdp(1, tepi[0]):.2f}, pengaruh terakumulasi {ale(1, tepi)[-1]:.2f}")

X, y, pasien, d = muat(); latih, val, uji = bagi_pasien(X, y, pasien); m = model().fit(X.iloc[latih], y.iloc[latih])
logit = lambda E: m.predict(E, raw_score=True); p = m.predict_proba(X.iloc[uji])[:, 1]; i = uji[int(np.argsort(-p)[len(p) // 50])]
def setempat(i, banyak, benih, lebar=.75):
    """Kolom yang tidak dipertahankan diisi nilai pasien lain, lalu garis lurus berbobot dicocokkan."""
    a = np.random.default_rng(benih); Z = a.random((banyak, X.shape[1])) < .5; E = X.iloc[a.choice(latih, banyak)].reset_index(drop=True); b = X.iloc[i]
    for j, k in enumerate(X.columns): E[k] = E[k].mask(Z[:, j], b[k])
    w = np.exp(-((1 - Z.mean(1)) ** 2) / lebar ** 2 * 4); r = Ridge(1.0).fit(Z, logit(E), sample_weight=w); return r.coef_, r.score(Z, logit(E), w)
k, r2 = setempat(i, 5000, 0); print(f"\npasien yang sama dengan contoh SHAP, skor {logit(X.iloc[[i]])[0]:+.2f}, kecocokan garis lurus R2 {r2:.2f}")
S = m.predict_proba(X.iloc[[i]], pred_contrib=True)[0, :-1]; print("kolom                        garis lurus    SHAP")
for j in np.argsort(-np.abs(k))[:4]: print(f"{X.columns[j]:<28} {k[j]:+10.2f} {S[j]:+8.2f}")
print("\nbanyak contoh buatan   tiga alasan teratas sama persis pada dua undian")
for banyak in (200, 1000, 5000):
    T = [frozenset(np.argsort(-np.abs(setempat(i, banyak, s)[0]))[:3]) for s in range(8)]; print(f"{banyak:12d} {np.mean([T[u] == T[v] for u in range(8) for v in range(u)]):28.2f}")

O = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(X.iloc[latih].astype(str)); angka = X.select_dtypes("number").columns
G = O.transform(X.astype(str)); G[:, [X.columns.get_loc(k) for k in angka]] = X[angka].to_numpy(); L = logit(X)
print("\npohon peniru model penuh   daun   kesetiaan R2 pada data uji")
for lapis in (2, 3, 4, 6, 8):
    t = DecisionTreeRegressor(max_depth=lapis, min_samples_leaf=100, random_state=7).fit(G[latih], L[latih]); print(f"{lapis:6d} lapis {t.get_n_leaves():19d} {r2_score(L[uji], t.predict(G[uji])):12.2f}")
