"""Menebak pasangan barang yang baru akan dibeli bersama pada paruh tahun berikutnya."""
import numpy as np
import polars as pl
import torch
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from data_ritel import muat
from k17_graf import jaringan

d = muat()
T = [pl.datetime(*t) for t in ((2009, 12, 1), (2010, 6, 1), (2010, 12, 1), (2011, 6, 1))]
P = [d.filter(pl.col("waktu").is_between(a, b, closed="left")) for a, b in zip(T, T[1:])]
def cukup(x, n): return set(x["kode"].value_counts().filter(pl.col("count") >= n)["kode"])
kode = sorted(set.intersection(*(cukup(p, 30) for p in P)))               # dijual pada ketiga paruh tahun
n = len(kode)
(A0, C0, _), (A1, C1, _), (A2, _, _) = (jaringan(p, kode, 8) for p in P)
i, j = np.triu_indices(n, 1)
def fitur(A):
    A = A.astype(float); g = A.sum(1); s = A @ A
    adamic = A @ (A / np.log(np.maximum(g, 2))[:, None])
    gab = g[:, None] + g[None] - s
    return {"derajat kedua barang": np.outer(g, g), "tetangga bersama": s, "Jaccard": s / np.maximum(gab, 1), "Adamic-Adar": adamic}
def pasangan(A, B):
    m = ~A[i, j]                                                          # hanya pasangan yang belum bertautan
    return i[m], j[m], B[i[m], j[m]].astype(int)
li, lj, ly = pasangan(A0, A1)                                             # paruh pertama ke kedua, untuk melatih
ui, uj, uy = pasangan(A1, A2)                                             # paruh kedua ke ketiga, untuk menguji
print(f"barang {n}, tautan lama {A1.sum() // 2}, pasangan yang diuji {len(uy)}, tautan baru {uy.sum()} ({uy.mean():.4f})")
F0, F1 = fitur(A0), fitur(A1)
skor = {k: v[ui, uj] for k, v in F1.items()}
def jual(x):
    n = dict(x["kode"].value_counts().iter_rows())
    return np.array([n[k] for k in kode], float)
j0, j1 = jual(P[0]), jual(P[1])
def tanpa(a, b, C, n):
    kecil, besar, sama = np.minimum(n[a], n[b]), np.maximum(n[a], n[b]), C[a, b]
    return np.column_stack([kecil, besar, sama, sama / (kecil * besar)])
def gabung(F, a, b, C, n):
    return np.column_stack([tanpa(a, b, C, n)] + [v[a, b] for v in F.values()])
atur = dict(n_estimators=200, learning_rate=0.05, min_child_samples=200, random_state=7, n_jobs=4, verbose=-1)
def ukur(X0, X2): return LGBMClassifier(**atur).fit(X0, ly).predict_proba(X2)[:, 1]
skor["LightGBM tanpa graf"] = ukur(tanpa(li, lj, C0, j0), tanpa(ui, uj, C1, j1))
skor["LightGBM dengan graf"] = ukur(gabung(F0, li, lj, C0, j0), gabung(F1, ui, uj, C1, j1))

class GCN(torch.nn.Module):
    """Dua lapis penyebaran pada tautan, di atas vektor barang yang dipelajari."""
    def __init__(s, lapis):
        super().__init__(); s.E = torch.nn.Embedding(n, 32); torch.nn.init.normal_(s.E.weight, std=0.1); s.lapis = lapis
    def forward(s, N):
        z = [s.E.weight]
        for _ in range(s.lapis): z.append(N @ z[-1])
        return torch.stack(z).mean(0)
def normal(A):
    A = torch.tensor(A, dtype=torch.float32); g = A.sum(1).clamp(min=1) ** -0.5
    return g[:, None] * A * g[None]
def latih(lapis, benih):
    torch.manual_seed(benih); m = GCN(lapis); N = normal(A1); o = torch.optim.Adam(m.parameters(), 0.02, weight_decay=1e-5)
    p = torch.tensor(np.argwhere(np.triu(A1)))
    for _ in range(150):
        z = m(N); b = torch.randint(0, n, (len(p),))
        beda = (z[p[:, 0]] * z[p[:, 1]]).sum(1) - (z[p[:, 0]] * z[b]).sum(1)
        loss = torch.nn.functional.softplus(-beda).mean(); o.zero_grad(); loss.backward(); o.step()
    with torch.no_grad(): z = m(N).numpy()
    return (z[ui] * z[uj]).sum(1)
for nama, l in (("vektor tanpa penyebaran", 0), ("jaringan saraf graf", 2)):
    skor[nama] = np.mean([latih(l, s) for s in range(3)], 0)
print("\ncara                        ROC-AUC      AP   tepat pada 200 teratas")
for k, v in skor.items():
    print(f"{k:<26} {roc_auc_score(uy, v):8.3f} {average_precision_score(uy, v):7.3f} {uy[np.argsort(-v)[:200]].mean():14.3f}")
