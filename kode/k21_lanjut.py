"""Kelompok yang seragam, pertanyaan berulang, dan tiga cara mengurangi ketimpangan."""
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from k21_adil import G, X, d, kolom, lipat, y

q = d.assign(gol=np.digitize(d["Age at enrollment"], [20, 25, 35]), y=y).groupby(["Course", "gol", "Gender"])["y"].agg(["size", "mean"]); b = q[q["size"] >= 5]
print(f"kelompok berisi 5 orang atau lebih {len(b)}, seluruh anggotanya bernasib sama {b['mean'].isin([0, 1]).sum()}\norang di dalam kelompok seragam {b.loc[b['mean'].isin([0, 1]), 'size'].sum()}, kelompok dengan 90% atau lebih senasib {((b['mean'] >= .9) | (b['mean'] <= .1)).sum()}")
a = np.random.default_rng(7); print("\npertanyaan yang sama diulang, jawaban sebenarnya 150, epsilon 0,5 setiap kali\nbanyak pertanyaan   epsilon habis   galat rata-rata dari para penanya")
for k in (1, 10, 100, 1000): print(f"{k:17d} {k * .5:15.1f} {np.abs(a.laplace(0, 2, (4000, k)).mean(1)).mean():20.2f}")
g = G["laki-laki"]; w = np.ones(len(y))
for s in (0, 1):
    for v in (0, 1): i = (g == s) & (y == v); w[i] = (g == s).mean() * (y == v).mean() / i.mean()
def ramal(X, w=None): return cross_val_predict(LGBMClassifier(n_estimators=200, learning_rate=.03, num_leaves=15, min_child_samples=30, random_state=7, n_jobs=2, verbose=-1), X, y, cv=lipat, method="predict_proba", params=None if w is None else {"sample_weight": w})[:, 1]
print(f"\nbobot latih: perempuan berhenti {w[~g & (y == 1)][0]:.2f}, tidak {w[~g & (y == 0)][0]:.2f}; laki-laki berhenti {w[g & (y == 1)][0]:.2f}, tidak {w[g & (y == 0)][0]:.2f}")
def baris(nama, p, t): r = lambda s, v: t[(g == s) & (y == v)].mean(); print(f"{nama:<28} {roc_auc_score(y, p):8.3f} {y[t].mean():9.3f} {r(1, 1) - r(0, 1):14.3f} {r(1, 0) - r(0, 0):16.3f}")
p = ramal(X); batas = lambda p: p >= np.quantile(p, .7); tutup = ramal(X.drop(columns=[kolom["Gender"]])); timbang = ramal(X, w)
print("\nselisih laki-laki dikurangi perempuan\ncara                          ROC-AUC   presisi   selisih        selisih salah\n                                                  tertangkap     sasaran")
baris("tanpa perbaikan", p, batas(p)); baris("kolom dibuang", tutup, batas(tutup)); baris("data latih ditimbang", timbang, batas(timbang))
def cocok(v, sasaran): return np.where(g, p >= np.quantile(p[g & (y == v)], 1 - sasaran), p >= np.quantile(p[~g & (y == v)], 1 - sasaran))
baris("ambang, tertangkap sama", p, cocok(1, batas(p)[y == 1].mean())); baris("ambang, salah sasaran sama", p, cocok(0, batas(p)[y == 0].mean()))
print("\nkecocokan peluang            diramalkan   terjadi"); t = batas(p)
for n, i in (("perempuan", ~g), ("laki-laki", g)):
    for lo, hi in ((.0, .3), (.3, .7), (.7, 1.01)): k = i & (p >= lo) & (p < hi); print(f"{n:<10} peluang {lo:.1f} sampai {min(hi, 1):.1f} {p[k].mean():9.2f} {y[k].mean():9.2f}")
