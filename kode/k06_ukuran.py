"""Ukuran klasifikasi pada berbagai ambang, makna ROC-AUC, pengaruh laju kejadian, dan kurva keputusan."""
import numpy as np
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score
from data_pasien import bagi_pasien, model, muat

X, y, pasien, d = muat()
latih, kal, uji = bagi_pasien(X, y, pasien)
y1 = y.iloc[uji].to_numpy()
p = model().fit(X.iloc[latih], y.iloc[latih]).predict_proba(X.iloc[uji])[:, 1]
b = model(class_weight="balanced").fit(X.iloc[latih], y.iloc[latih]).predict_proba(X.iloc[uji])[:, 1]

def hitung(y, t):
    return ((t & (y == 1)).sum(), (t & (y == 0)).sum(), (~t & (y == 1)).sum(), (~t & (y == 0)).sum())

print("ambang     TP     FP     FN     TN   presisi  recall  spesifisitas     F1    MCC")
for a in (0.05, 0.10, 0.15, 0.20, 0.30, 0.50):
    tp, fp, fn, tn = hitung(y1, p >= a)
    print(f"{a:6.2f} {tp:6d} {fp:6d} {fn:6d} {tn:6d} {tp / (tp + fp):9.3f} {tp / (tp + fn):7.3f} {tn / (tn + fp):13.3f}"
          f" {2 * tp / (2 * tp + fp + fn):6.3f} {matthews_corrcoef(y1, p >= a):6.3f}")

acak = np.random.default_rng(7)
A, B = acak.choice(p[y1 == 1], 1_000_000), acak.choice(p[y1 == 0], 1_000_000)
print(f"\nROC-AUC {roc_auc_score(y1, p):.3f}; pasangan yang urutannya benar {(A > B).mean() + (A == B).mean() / 2:.3f}")

print("\nlaju kejadian   ROC-AUC      AP   AP dibagi laju")
pos, neg = np.flatnonzero(y1 == 1), np.flatnonzero(y1 == 0)
for laju in (0.01, 0.05, 0.116, 0.30, 0.50):
    h = []
    for _ in range(20):
        if laju < y1.mean(): i = np.r_[acak.choice(pos, int(len(neg) * laju / (1 - laju)), False), neg]
        else: i = np.r_[pos, acak.choice(neg, min(len(neg), int(len(pos) * (1 - laju) / laju)), False)]
        h.append((roc_auc_score(y1[i], p[i]), average_precision_score(y1[i], p[i])))
    r, a = np.mean(h, 0)
    print(f"{laju:13.3f} {r:9.3f} {a:7.3f} {a / laju:16.1f}")

print("\npasien teratas   presisi   kelipatan   bagian kejadian terjaring")
u = np.argsort(-p, kind="stable")
for q in (0.01, 0.05, 0.10, 0.20):
    k = int(len(p) * q); s = y1[u[:k]]
    print(f"{q:14.0%} {s.mean():9.3f} {s.mean() / y1.mean():11.1f} {s.sum() / y1.sum():27.3f}")

print("\nmanfaat bersih per 1000 pasien menurut kurva keputusan")
print("ambang   semua ditindak   model terkalibrasi   model berbobot kelas")
for t in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
    nb = lambda s: 1000 * ((s & (y1 == 1)).mean() - (s & (y1 == 0)).mean() * t / (1 - t))
    print(f"{t:6.2f} {nb(np.ones(len(p), bool)):16.1f} {nb(p >= t):20.1f} {nb(b >= t):22.1f}")

print("\nuraian Brier       tak pasti - pemisahan + ketidakandalan = Brier")
for nama, s in (("tanpa bobot", p), ("bobot kelas", b)):
    g = np.array_split(np.argsort(s, kind="stable"), 50); m = y1.mean()
    s = s.copy()
    for i in g: s[i] = s[i].mean()
    w = np.array([len(i) for i in g]) / len(s); o = np.array([y1[i].mean() for i in g]); f = np.array([s[i[0]] for i in g])
    a, r, k = m * (1 - m), w @ (o - m) ** 2, w @ (f - o) ** 2
    print(f"{nama:<18} {a:9.4f} {r:11.4f} {k:16.4f} {np.mean((s - y1) ** 2):7.4f}")
