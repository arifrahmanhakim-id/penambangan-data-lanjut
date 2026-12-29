"""Mengubah hasil evaluasi ketika kejadian lebih jarang atau lebih sering di tempat pemakaian"""
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from data_pasien import muat, bagi_pasien, model

X, y, pasien, _ = muat()
latih, kal, uji = bagi_pasien(X, y, pasien); a = np.random.default_rng(7)
m = model().fit(X.iloc[latih], y.iloc[latih])
p, t = m.predict_proba(X.iloc[uji])[:, 1], y.iloc[uji].to_numpy(); asal = y.iloc[latih].mean()
ambang = np.quantile(p, .9); se, sp = (p[t == 1] >= ambang).mean(), (p[t == 0] < ambang).mean()
print(f"laju kejadian latih {asal:.3f}, ambang {ambang:.3f}, kepekaan {se:.3f}, kekhususan {sp:.3f}")

def geser(p, dari, ke):
    """Memindahkan peluang ke laju kejadian yang baru."""
    r = p / (1 - p) * (ke / (1 - ke)) / (dari / (1 - dari)); return r / (1 + r)

def undi(laju, n=8000):
    """Contoh uji baru dengan laju kejadian yang ditetapkan."""
    k = round(n * laju); return np.r_[a.choice(np.flatnonzero(t == 1), k), a.choice(np.flatnonzero(t == 0), n - k)]

print("\n laju   presisi hitung   presisi nyata     AUC      AP   Brier asli   Brier digeser         laju saja")
for laju in (0.02, 0.05, 0.115, 0.30, 0.50):
    i = undi(laju); q, b = p[i], t[i]; g = geser(q, asal, laju)
    hitung = se * laju / (se * laju + (1 - sp) * (1 - laju))
    print(f"{laju:5.3f} {hitung:16.3f} {b[q >= ambang].mean():15.3f} {roc_auc_score(b, q):7.3f} {average_precision_score(b, q):7.3f} {brier_score_loss(b, q):12.4f} {brier_score_loss(b, g):15.4f} {laju * (1 - laju):17.4f}")

def taksir(q, dari, langkah=500):
    """Laju kejadian baru tanpa label, dengan perulangan Saerens dan rekan-rekan."""
    ke = dari
    for _ in range(langkah):
        baru = geser(q, dari, ke).mean()
        if abs(baru - ke) < 1e-7: break
        ke = baru
    return ke
print("\nmenaksir laju tanpa label, rata-rata 20 undian")
print("laju nyata   rata-rata peluang   dari ambang   perulangan")
for laju in (0.02, 0.05, 0.115, 0.30, 0.50):
    H = []
    for _ in range(20):
        q = p[undi(laju)]; H.append((q.mean(), np.clip(((q >= ambang).mean() - (1 - sp)) / (se + sp - 1), 0, 1), taksir(q, asal)))
    H = np.array(H); print(f"{laju:10.3f} {H[:, 0].mean():19.3f} {H[:, 1].mean():13.3f} {H[:, 2].mean():12.3f}   simpangan {H[:, 1].std():.3f} dan {H[:, 2].std():.3f}")
