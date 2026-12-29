"""Random forest: jumlah pohon, korelasi antarpohon, taksiran dari luar kantong, dan pentingnya kolom."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OrdinalEncoder
from data_pasien import bagi_pasien, muat

X, y, pasien, d = muat(); latih, val, uji = bagi_pasien(X, y, pasien)
K = X.select_dtypes("category").columns; Z = X.copy(); Z[K] = OrdinalEncoder().fit_transform(X[K])
Z["derau"] = np.random.default_rng(7).random(len(Z)); nama, Z, y = list(Z.columns), Z.to_numpy(float), y.to_numpy()
H = lambda n, **k: RandomForestClassifier(n, n_jobs=4, random_state=7, **{**dict(min_samples_leaf=20, max_features="sqrt"), **k})
m = H(400, oob_score=True).fit(Z[latih], y[latih])
T = np.array([t.predict_proba(Z[val])[:, 1] for t in m.estimators_])
print("banyak pohon   ROC-AUC validasi")
for n in (1, 5, 20, 50, 100, 200, 400): print(f"{n:12d} {roc_auc_score(y[val], T[:n].mean(0)):18.3f}")
print(f"\nluar kantong {roc_auc_score(y[latih], m.oob_decision_function_[:, 1]):.3f}, validasi {roc_auc_score(y[val], T.mean(0)):.3f}, latih {roc_auc_score(y[latih], m.predict_proba(Z[latih])[:, 1]):.3f}")
print("\nkolom per cabang   korelasi antarpohon   ROC-AUC satu pohon   ROC-AUC hutan 100")
for k in (1, 3, 6, 15, len(nama)):
    h = H(100, max_features=k).fit(Z[latih], y[latih]); Q = np.array([t.predict_proba(Z[val])[:, 1] for t in h.estimators_])
    C = np.corrcoef(Q[:40])[np.triu_indices(40, 1)].mean()
    print(f"{k:16d} {C:21.3f} {np.mean([roc_auc_score(y[val], q) for q in Q[:40]]):20.3f} {roc_auc_score(y[val], Q.mean(0)):19.3f}")
h = H(100, min_samples_leaf=1).fit(Z[latih], y[latih]); i = np.random.default_rng(7).choice(val, 6000, replace=False)
G, P = h.feature_importances_, permutation_importance(h, Z[i], y[i], scoring="roc_auc", n_repeats=3, random_state=7).importances_mean
print("\nkolom                      urutan menurut Gini   urutan menurut pengacakan")
gu, pu = (np.argsort(np.argsort(-v)) + 1 for v in (G, P))
terpilih = {*np.argsort(-G)[:6], nama.index("derau"), nama.index("number_inpatient")}
for j in sorted(terpilih, key=lambda j: gu[j]):
    print(f"{nama[j]:<27} {gu[j]:15d} {pu[j]:25d}")
