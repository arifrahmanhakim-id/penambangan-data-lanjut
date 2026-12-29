"""Memilih fitur dengan kolom acak sebagai pembanding, dan akibat memilih sebelum membagi data."""
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from data_pasien import bagi_pasien, model, muat

acak = np.random.default_rng(7)
b = np.repeat([0, 1], 50)
pilih = SelectKBest(f_classif, k=20)
skor = lambda m, A: cross_val_score(m, A, b, cv=10).mean()
salah, benar = [], []
for _ in range(20):
    A = acak.normal(size=(100, 5000))
    salah.append(skor(LogisticRegression(), pilih.fit_transform(A, b)))
    benar.append(skor(make_pipeline(pilih, LogisticRegression()), A))
print("data acak, 100 baris dan 5000 kolom, rata-rata 20 ulangan")
print(f"akurasi, fitur dipilih sebelum data dibagi {np.mean(salah):.2f}")
print(f"akurasi, fitur dipilih di setiap lipatan   {np.mean(benar):.2f}")

X, y, pasien, d = muat()
latih, kal, uji = bagi_pasien(X, y, pasien)
X = X.assign(**{f"acak_{i}": acak.normal(size=len(X)) for i in range(5)})
m = model(n_estimators=150).fit(X.iloc[latih], y.iloc[latih])
sub = acak.choice(kal, 10000, replace=False)
p = permutation_importance(m, X.iloc[sub], y.iloc[sub], scoring="roc_auc", n_repeats=5, random_state=7, n_jobs=2)
nilai = dict(zip(X.columns, p.importances_mean))
batas = max(v for k, v in nilai.items() if k.startswith("acak_"))
urut = sorted(nilai.items(), key=lambda t: -t[1])
print(f"\nkolom terpenting (penurunan ROC-AUC bila diacak), batas kolom acak {batas:.4f}")
for k, v in urut[:8]:
    print(f"{k:<26} {v:.4f}")
bagi = dict(zip(X.columns, m.booster_.feature_importance("split")))
print("pemakaian kolom acak menurut hitungan percabangan: peringkat terbaik",
      1 + min(sorted(bagi, key=bagi.get, reverse=True).index(k) for k in bagi if k.startswith("acak_")), "dari", len(bagi))
asli = [k for k in X.columns if not k.startswith("acak_")]
simpan = [k for k, v in urut if v > 2 * max(batas, 0.0001) and k in asli]
print(f"\nkolom asli {len(asli)}, disimpan {len(simpan)}")
for nama, k in (("semua kolom asli", asli), ("kolom terpilih", simpan), ("lima teratas", [k for k, _ in urut[:5]])):
    q = model().fit(X[k].iloc[latih], y.iloc[latih]).predict_proba(X[k].iloc[uji])[:, 1]
    print(f"{nama:<18} {len(k):3d} kolom, ROC-AUC {roc_auc_score(y.iloc[uji], q):.3f}")
