"""Pemantauan prediktif, pengulangan kerja, dan serah terima antarunit."""
from collections import Counter
import numpy as np
import polars as pl
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from data_layanan import muat

d = muat(); unit = "unit"
J = {k: (g, w, u) for k, g, w, u in d.group_by("kasus", maintain_order=True).agg("kegiatan", "waktu", unit).iter_rows()}
KEG = sorted(d["kegiatan"].unique().to_list())
y = np.array(["Rawat intensif" in g or "Masuk ICU" in g or "Masuk ruang intensif" in g for g, _, _ in J.values()], int)
print(f"kasus masuk ruang intensif {y.sum()} dari {len(y)}")
def awal(g, w, n):
    """Hanya n kejadian pertama yang boleh dilihat."""
    c = Counter(g[:n]); t = [(x - w[0]).total_seconds() / 3600 for x in w[:n]]
    return [c[k] for k in KEG] + [t[-1], max(np.diff(t), default=0), len(g[:n])]
INTENSIF = [k for k in KEG if "intensif" in k.lower() or "ICU" in k]
print("\nkejadian dilihat   kasus tersisa   masuk intensif   ROC-AUC      AP")
for n in (4, 6, 8, 10, 12):
    m = [i for i, (g, _, _) in enumerate(J.values()) if len(g) >= n and not any(k in g[:n] for k in INTENSIF)]; L = list(J.values())
    X, t = np.array([awal(L[i][0], L[i][1], n) for i in m], float), y[m]; S = []
    for b in range(5):
        q = np.zeros(len(t))
        for l, u in StratifiedKFold(5, shuffle=True, random_state=b).split(X, t):
            q[u] = LGBMClassifier(n_estimators=80, learning_rate=.05, num_leaves=7, min_child_samples=20, random_state=b, verbose=-1, n_jobs=2).fit(X[l], t[l]).predict_proba(X[u])[:, 1]
        S.append((roc_auc_score(t, q), average_precision_score(t, q)))
    print(f"{n:16d} {len(m):15d} {t.mean():16.3f} {np.mean(S, 0)[0]:9.3f} {np.mean(S, 0)[1]:7.3f}")
print("\nkegiatan           kasus   diulang   ulangan rata-rata")
for k in ("Uji leukosit", "Uji CRP", "Uji laktat", "Masuk ruang rawat"):
    c = np.array([g.count(k) for g, _, _ in J.values()]); print(f"{k:<18} {np.sum(c > 0):5d} {np.mean(c[c > 0] > 1):9.3f} {c[c > 0].mean():15.1f}")
S = Counter((a, b) for _, _, u in J.values() for a, b in zip(u, u[1:]) if a != b); n = sum(S.values())
print(f"\nserah terima antarunit {n}, unit {d[unit].n_unique()}\ndari   ke   banyak   bagian")
for (a, b), c in S.most_common(5): print(f"{a:<6} {b:<4} {c:6d} {c / n:8.3f}")
