"""Akibat menyeimbangkan kelas terhadap urutan, ambang, dan peluang."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from data_pasien import bagi_pasien, model, muat

X, y, pasien, d = muat()
latih, val, uji = bagi_pasien(X, y, pasien)
acak = np.random.default_rng(7)
yl, yu = y.iloc[latih].to_numpy(), y.iloc[uji].to_numpy()
ada, tidak = latih[yl == 1], latih[yl == 0]
sedikit = np.r_[ada, acak.choice(tidak, len(ada), replace=False)]
banyak = np.r_[tidak, acak.choice(ada, len(tidak))]
beta = len(ada) / len(tidak)
P = {}
for nama, i, kw in (("data apa adanya", latih, {}), ("bobot kelas", latih, {"class_weight": "balanced"}),
                    ("mayoritas dikurangi", sedikit, {}), ("minoritas digandakan", banyak, {})):
    P[nama] = model(**kw).fit(X.iloc[i], y.iloc[i]).predict_proba(X.iloc[uji])[:, 1]
q = P["mayoritas dikurangi"]
P["dikurangi + koreksi"] = beta * q / (beta * q + 1 - q)
print(f"baris latih {len(latih)}, dikurangi {len(sedikit)}, digandakan {len(banyak)}, beta {beta:.4f}")
print(f"laju kejadian data uji {yu.mean():.3f}")
print("                                                 ambang 0.5         recall 10%")
print("cara                    AUC     AP peluang  Brier  recall  presisi    teratas")
for n, p in P.items():
    t = p >= 0.5; atas = np.argsort(-p)[:len(p) // 10]
    print(f"{n:<21} {roc_auc_score(yu, p):.3f}  {average_precision_score(yu, p):.3f} {p.mean():7.3f} {((p - yu) ** 2).mean():6.3f}"
          f" {yu[t].sum() / yu.sum():7.3f} {yu[t].mean() if t.any() else 0:8.3f} {yu[atas].sum() / yu.sum():10.3f}")
