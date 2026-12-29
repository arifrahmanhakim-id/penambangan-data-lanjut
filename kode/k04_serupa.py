"""Validasi lawan antara data latih dan data uji."""
import numpy as np
import polars as pl
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from data_udara import DATA

d = (pl.read_parquet(DATA / "udara_bersih.parquet").filter(pl.col("station") == "Dongsi").sort("waktu")
     .with_columns(jam=pl.col("waktu").dt.hour(), hari=pl.col("waktu").dt.ordinal_day(), nomor=pl.int_range(pl.len())))
K = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM", "NO2", "O3", "jam", "hari", "nomor"]
acak = np.random.default_rng(7).random(d.height) < 0.25
lalu = (d["waktu"] >= pl.select(pl.datetime(2016, 3, 1)).item()).to_numpy()
panas = d["waktu"].dt.month().is_in([6, 7, 8]).to_numpy()
def bedakan(X, uji):
    m = LGBMClassifier(n_estimators=150, num_leaves=15, verbose=-1, n_jobs=4, random_state=7)
    p = cross_val_predict(m, X, uji, cv=StratifiedKFold(4, shuffle=True, random_state=7), method="predict_proba")[:, 1]
    return roc_auc_score(uji, p), m.fit(X, uji).booster_.feature_importance("gain")
print("data uji                     kolom           ROC-AUC pembeda   kolom paling membedakan")
for nama, uji in (("diundi acak", acak), ("tahun terakhir", lalu), ("musim panas saja", panas)):
    for teks, kolom in (("semua", K), ("tanpa penanda waktu", [k for k in K if k not in ("nomor", "hari")])):
        a, g = bedakan(d.select(kolom).to_pandas(), uji)
        print(f"{nama:<18} {teks:<24} {a:14.3f}   {', '.join(kolom[i] for i in np.argsort(-g)[:3])}")
