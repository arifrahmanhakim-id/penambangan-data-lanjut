"""Akurasi yang menipu, lalu pengaruh cara membagi data terhadap hasil evaluasi."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import OrdinalEncoder
from data_pasien import bagi_pasien, model, muat

X, y, pasien, d = muat()
print(f"kunjungan {len(y)}, pasien {pasien.nunique()}, kembali <30 hari {y.mean():.3f}")
print(f"kunjungan milik pasien berulang {pasien.duplicated(keep=False).mean():.3f}")

latih, kal, uji = bagi_pasien(X, y, pasien)
m = model().fit(X.iloc[latih], y.iloc[latih])
p = m.predict_proba(X.iloc[uji])[:, 1]
print(f"\nlatih {len(latih)}, kalibrasi {len(kal)}, uji {len(uji)}")
print("model               akurasi  recall  ROC-AUC     AP")
for nama, s in (("selalu tidak", np.zeros(len(uji))), ("LightGBM", p)):
    t = (s >= 0.5).astype(int)
    yu = y.iloc[uji]
    print(f"{nama:<18} {accuracy_score(yu, t):8.3f} {t[yu == 1].mean():7.3f}"
          f" {roc_auc_score(yu, s):8.3f} {average_precision_score(yu, s):6.3f}")

# Bandingkan pembagian acak dengan pembagian per pasien
K = X.select_dtypes("category").columns
Z = X.copy()
Z[K] = OrdinalEncoder().fit_transform(X[K])
Z["pasien"] = pasien                          # kolom yang seharusnya tidak dipakai
H = lambda: RandomForestClassifier(150, min_samples_leaf=3, n_jobs=4, random_state=7)
print("\nROC-AUC lipatan silang 4 bagian       acak  per pasien")
for nama, data, buat in (("LightGBM", X, model), ("Hutan acak", Z.drop(columns="pasien"), H),
                         ("Hutan acak + nomor pasien", Z, H)):
    hasil = []
    for cara in (KFold(4, shuffle=True, random_state=7), GroupKFold(4, shuffle=True, random_state=7)):
        q = np.zeros(len(y))
        for a, b in cara.split(data, y, pasien):
            q[b] = buat().fit(data.iloc[a], y.iloc[a]).predict_proba(data.iloc[b])[:, 1]
        hasil.append(roc_auc_score(y, q))
    print(f"{nama:<34} {hasil[0]:8.3f} {hasil[1]:11.3f}")
