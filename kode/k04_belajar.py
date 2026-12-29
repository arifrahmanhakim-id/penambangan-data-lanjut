"""Kurva belajar untuk menaksir manfaat data tambahan, dan uji permutasi untuk hasil yang kecil"""
import numpy as np
from scipy.optimize import curve_fit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from data_pasien import muat, bagi_pasien, model

X, y, pasien, d = muat()
latih, _, uji = bagi_pasien(X, y, pasien); a = np.random.default_rng(7); yu = y.iloc[uji]
ukuran = [500, 1000, 2000, 4000, 8000, 16000, 32000, len(latih)]
print("baris latih   AUC latih   AUC uji   simpangan"); rata = []
for n in ukuran:
    h = []
    for i in range(5 if n <= 8000 else 2 if n < len(latih) else 1):
        p = a.permutation(latih)[:n]
        m = model(n_estimators=100, learning_rate=.05, min_child_samples=min(80, max(20, n // 100)), n_jobs=2).fit(X.iloc[p], y.iloc[p])
        h.append((roc_auc_score(y.iloc[p], m.predict_proba(X.iloc[p])[:, 1]), roc_auc_score(yu, m.predict_proba(X.iloc[uji])[:, 1])))
    h = np.array(h); rata.append(h[:, 1].mean())
    print(f"{n:11d} {h[:, 0].mean():11.3f} {h[:, 1].mean():9.3f} {h[:, 1].std(ddof=1) if len(h) > 1 else float('nan'):11.3f}")
pangkat = lambda n, a, b, c: a - b * n ** -c
u, r = np.array(ukuran, float), np.array(rata)
for batas in (5, 8):
    t, _ = curve_fit(pangkat, u[:batas], r[:batas], p0=(.68, 1, .4), bounds=([.5, 0, .05], [1, 50, 2]), maxfev=20000)
    print(f"kurva dari {batas} titik pertama: batas {t[0]:.3f}, pangkat {t[2]:.2f}, taksiran pada {ukuran[-1]} baris {pangkat(u[-1], *t):.3f}, pada 200000 baris {pangkat(2e5, *t):.3f}")

kol = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications", "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
alat = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
print("\nuji permutasi, regresi logistik, lima lipatan, 200 pengacakan")
print("baris   AUC asli   acak rata-rata   acak 95%   nilai p")
satu = d.drop_duplicates("patient_nbr").index.to_numpy()
for n in (100, 300, 1000):
    p = a.choice(satu, n, replace=False); A, b = d.loc[p, kol].to_numpy(float), y.loc[p].to_numpy()
    v = StratifiedKFold(5, shuffle=True, random_state=7); s = lambda t: cross_val_score(alat, A, t, cv=v, scoring="roc_auc").mean()
    asli = s(b); acak = np.array([s(a.permutation(b)) for _ in range(200)])
    print(f"{n:5d} {asli:10.3f} {acak.mean():16.3f} {np.quantile(acak, .95):10.3f} {(1 + (acak >= asli).sum()) / 201:9.3f}")
