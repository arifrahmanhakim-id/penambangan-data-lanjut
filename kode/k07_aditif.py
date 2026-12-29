"""Membandingkan model yang dapat dibaca langsung dengan model yang rumit."""
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier, export_text
from data_pasien import bagi_pasien, model, muat

X, y, pasien, d = muat()
latih, val, uji = bagi_pasien(X, y, pasien)
yl, yu = y.iloc[latih], y.iloc[uji]
angka = list(X.select_dtypes("number").columns)
pohon = DecisionTreeClassifier(max_depth=3, min_samples_leaf=500, random_state=7).fit(X[angka].iloc[latih], yl)
aditif = model(max_depth=1, num_leaves=2, n_estimators=600).fit(X.iloc[latih], yl)
penuh = model().fit(X.iloc[latih], yl)
print("model                          ROC-AUC uji")
for nama, p in (("pohon keputusan, 3 lapis", pohon.predict_proba(X[angka].iloc[uji])[:, 1]),
                ("aditif, pohon satu cabang", aditif.predict_proba(X.iloc[uji])[:, 1]),
                ("boosting penuh", penuh.predict_proba(X.iloc[uji])[:, 1])):
    print(f"{nama:<30} {roc_auc_score(yu, p):8.3f}")
print("\n" + export_text(pohon, feature_names=angka, max_depth=1, decimals=1, show_weights=False))
daun = pohon.apply(X[angka].iloc[latih])
print("daun, laju kembali:", " ".join(f"{yl.to_numpy()[daun == k].mean():.3f}" for k in np.unique(daun)))

# Model aditif: sumbangan setiap kolom hanya bergantung pada nilainya sendiri
S = aditif.predict_proba(X.iloc[uji], pred_contrib=True)
print("\nsumbangan pada skor (logit) menurut model aditif")
for k, nilai in (("number_inpatient", (0, 1, 2, 3, 5)), ("time_in_hospital", (1, 3, 5, 8, 12))):
    j, v = X.columns.get_loc(k), X[k].iloc[uji].to_numpy()
    print(f"{k:<18}", "  ".join(f"{a}: {S[v == a, j].mean():+.2f}" for a in nilai),
          f"  sebaran di dalam nilai {max(S[v == a, j].std() for a in nilai):.4f}")
