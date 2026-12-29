"""Menanamkan pengetahuan ke dalam boosting lewat kendala arah dan batas interaksi"""
import numpy as np
from sklearn.metrics import roc_auc_score
from data_pasien import muat, bagi_pasien, model

X, y, pasien, d = muat()
latih, kal, uji = bagi_pasien(X, y, pasien); a = np.random.default_rng(7)
naik = ["number_inpatient", "number_emergency", "number_outpatient", "number_diagnoses", "time_in_hospital"]
arah = [1 if k in naik else 0 for k in X.columns]

def langgar(m, kolom, nilai, contoh):
    """Bagian pasien yang peluangnya turun ketika kolom dinaikkan selangkah."""
    P = []
    for v in nilai:
        Z = contoh.copy(); Z[kolom] = v; P.append(m.predict_proba(Z)[:, 1])
    return (np.diff(P, axis=0) < -1e-9).any(0).mean(), np.mean(P, 1)

contoh = X.iloc[uji[:2000]]
print("baris latih   kendala   AUC uji   pasien dengan peluang turun")
for n in (1000, 5000, len(latih)):
    for nama, k in (("tanpa", {}), ("arah", dict(monotone_constraints=arah, monotone_constraints_method="advanced"))):
        auc, lg = [], []
        for u in range(3 if n < len(latih) else 1):
            p = a.permutation(latih)[:n] if n < len(latih) else latih
            m = model(n_estimators=100, learning_rate=.05, min_child_samples=20 if n < 10000 else 80, n_jobs=2, **k).fit(X.iloc[p], y.iloc[p])
            auc.append(roc_auc_score(y.iloc[uji], m.predict_proba(X.iloc[uji])[:, 1])); g, kurva = langgar(m, "number_inpatient", range(0, 9), contoh); lg.append(g)
        print(f"{n:11d} {nama:>9s} {np.mean(auc):9.4f} {np.mean(lg):15.3f}")
        if n == 5000 or n == len(latih): print("   rata-rata peluang pada 0 sampai 8 rawat inap", " ".join(f"{v:.3f}" for v in kurva))
print("\nbatas interaksi pada seluruh data latih")
nama = list(X.columns); riwayat = [nama.index(k) for k in naik[:3]]; lain = [i for i in range(len(nama)) if i not in riwayat]
for judul, k in (("bebas", {}), ("riwayat dan kolom lain terpisah", dict(interaction_constraints=[riwayat, lain])), ("tanpa interaksi sama sekali", dict(interaction_constraints=[[i] for i in range(len(nama))]))):
    m = model(n_estimators=100, learning_rate=.05, n_jobs=2, **k).fit(X.iloc[latih], y.iloc[latih])
    print(f"{judul:34s} {roc_auc_score(y.iloc[uji], m.predict_proba(X.iloc[uji])[:, 1]):.4f}")
