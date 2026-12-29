"""Nilai Shapley dari contoh kecil sampai satu pasien, dan akibat kolom kembar."""
from itertools import permutations
import numpy as np
from sklearn.metrics import roc_auc_score
from data_pasien import bagi_pasien, model, muat

nilai = {"": 10, "A": 16, "B": 12, "C": 10, "AB": 24, "AC": 16, "BC": 12, "ABC": 24}
bagian = dict.fromkeys("ABC", 0.0)
for urut in permutations("ABC"):
    ada = ""
    for f in urut:
        baru = "".join(sorted(ada + f)); bagian[f] += (nilai[baru] - nilai[ada]) / 6; ada = baru
print("contoh kecil", {k: round(v, 2) for k, v in bagian.items()}, "jumlah", round(sum(bagian.values()), 2))

X, y, pasien, d = muat()
latih, val, uji = bagi_pasien(X, y, pasien)
m = model().fit(X.iloc[latih], y.iloc[latih])
U = X.iloc[uji]
S = m.predict_proba(U, pred_contrib=True)      # kolom terakhir adalah nilai dasar
p = m.predict_proba(U)[:, 1]
print(f"selisih terbesar jumlah SHAP dan skor {np.abs(1 / (1 + np.exp(-S.sum(1))) - p).max():.1e}")
print(f"nilai dasar {S[0, -1]:.2f}, peluang dasar {1 / (1 + np.exp(-S[0, -1])):.3f}")
besar = np.abs(S[:, :-1]).mean(0)
print("\nkolom terbesar menurut rata-rata |SHAP|")
for j in np.argsort(-besar)[:6]:
    print(f"{X.columns[j]:<26} {besar[j]:.3f}")
i = int(np.argsort(-p)[len(p) // 50])
print(f"\nsatu pasien, peluang {p[i]:.3f}, skor {S[i].sum():+.2f}")
urut = np.argsort(-np.abs(S[i, :-1]))
for j in urut[:5]:
    print(f"{X.columns[j]:<26} = {str(U.iloc[i, j]):<12} {S[i, j]:+.2f}")
print(f"{'kolom lain':<41} {S[i, urut[5:]].sum():+.2f}")

# Kolom kembar membagi kepentingan
Z = X.assign(kembaran=X.number_inpatient + np.random.default_rng(7).normal(0, 0.01, len(X)))
k = model().fit(Z.iloc[latih], y.iloc[latih])
T = np.abs(k.predict_proba(Z.iloc[uji], pred_contrib=True)).mean(0)
acak = np.random.default_rng(7).permutation(len(uji))
def turun(m, D, kolom):
    E = D.iloc[uji].copy(); a = roc_auc_score(y.iloc[uji], m.predict_proba(E)[:, 1])
    E[kolom] = E[kolom].to_numpy()[acak]
    return a - roc_auc_score(y.iloc[uji], m.predict_proba(E)[:, 1])
j = X.columns.get_loc("number_inpatient")
print("\nkolom                            |SHAP|   penurunan ROC-AUC")
print(f"number_inpatient sendirian       {besar[j]:.3f} {turun(m, X, ['number_inpatient']):12.3f}")
print(f"number_inpatient dengan kembaran {T[j]:.3f} {turun(k, Z, ['number_inpatient']):12.3f}")
print(f"kembarannya                      {T[len(X.columns)]:.3f} {turun(k, Z, ['kembaran']):12.3f}")
print(f"keduanya diacak bersama                {turun(k, Z, ['number_inpatient', 'kembaran']):12.3f}")
