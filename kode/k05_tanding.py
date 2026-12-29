"""Membandingkan lima model dengan anggaran penyetelan yang sama."""
import sys, time
import numpy as np
from catboost import CatBoostClassifier
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier
from data_pasien import bagi_pasien, model, muat

X, y, pasien, d = muat()
latih, val, uji = bagi_pasien(X, y, pasien)
K = list(X.select_dtypes("category").columns)
N = [k for k in X.columns if k not in K]
def tabel(m, skala=False):
    satu = OneHotEncoder(handle_unknown="ignore", min_frequency=50)
    return make_pipeline(make_column_transformer((satu, K), (StandardScaler() if skala else "passthrough", N)), m)

teks = FunctionTransformer(lambda Z: Z.assign(**{k: Z[k].astype(object).fillna("kosong").astype(str) for k in K}))
BANYAK = 10
def undi(a):
    """Satu susunan parameter dengan rentang yang setara."""
    return dict(laju=float(np.exp(a.uniform(np.log(0.02), np.log(0.2)))),
                dalam=int(a.integers(3, 9)), bagian=float(a.uniform(0.4, 1)),
                l2=float(np.exp(a.uniform(0, np.log(30)))),
                pohon=int(a.integers(100, 401)))
BUAT = {
    "Regresi logistik": lambda p, a: tabel(LogisticRegression(C=float(np.exp(a.uniform(np.log(0.003), np.log(3)))), max_iter=1000), True),
    "Random forest": lambda p, a: make_pipeline(make_column_transformer((OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), K), remainder="passthrough"),
        RandomForestClassifier(150, min_samples_leaf=int(a.integers(5, 60)), max_features=p["bagian"] / 2, max_samples=0.5, n_jobs=4, random_state=7)),
    "XGBoost": lambda p, a: XGBClassifier(n_estimators=p["pohon"], learning_rate=p["laju"], max_depth=p["dalam"], colsample_bytree=p["bagian"],
                                          reg_lambda=p["l2"], enable_categorical=True, tree_method="hist", n_jobs=4, random_state=7),
    "LightGBM": lambda p, a: model(n_estimators=p["pohon"], learning_rate=p["laju"], num_leaves=2 ** p["dalam"] - 1, colsample_bytree=p["bagian"], reg_lambda=p["l2"]),
    "CatBoost": lambda p, a: make_pipeline(teks, CatBoostClassifier(iterations=p["pohon"], learning_rate=p["laju"], depth=p["dalam"], rsm=p["bagian"], l2_leaf_reg=p["l2"],
                                                cat_features=K, one_hot_max_size=30, max_ctr_complexity=1, thread_count=4, verbose=0, random_seed=7, allow_writing_files=False))}
pilih = sys.argv[1:] or list(BUAT)
print("model              validasi: terburuk  tengah  terbaik   uji AUC  uji AP    detik")
for nama in pilih:
    acak, hasil, detik = np.random.default_rng(7), [], []
    for _ in range(BANYAK):
        m = BUAT[nama](undi(acak), acak)
        t = time.perf_counter(); m.fit(X.iloc[latih], y.iloc[latih]); detik.append(time.perf_counter() - t)
        hasil.append((roc_auc_score(y.iloc[val], m.predict_proba(X.iloc[val])[:, 1]), m))
    v = sorted(h[0] for h in hasil)
    p = max(hasil, key=lambda h: h[0])[1].predict_proba(X.iloc[uji])[:, 1]
    print(f"{nama:<18} {v[0]:18.3f} {np.median(v):7.3f} {v[-1]:8.3f} {roc_auc_score(y.iloc[uji], p):9.3f} {average_precision_score(y.iloc[uji], p):7.3f} {np.median(detik):8.1f}", flush=True)
