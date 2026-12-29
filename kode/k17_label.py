"""Menebak jenis simpul dari jaringan saja: suara tetangga, penyebaran label, dan vektor dari jalan acak."""
import networkx as nx
import numpy as np
from scipy.sparse import coo_matrix, diags, identity
from scipy.sparse.linalg import svds
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from data_github import muat

G, y = muat(); A = nx.to_scipy_sparse_array(G, nodelist=range(len(y)), format="csr", dtype=float); y = np.asarray(y).astype(int)
k = np.asarray(A.sum(1)).ravel(); P = diags(1 / np.maximum(k, 1)) @ A; H = diags(k ** -.5) @ A @ diags(k ** -.5); n = len(y)
def suara(l):
    s = np.zeros(n); t = np.zeros(n); s[l] = y[l]; t[l] = 1; b = P @ t; m = y[l].mean()
    return np.where(b > 0, (P @ s) / np.maximum(b, 1e-12), m)
def sebar(l, a=0.85, langkah=30):
    """F <- a H F + (1-a) Y untuk dua kelas."""
    Y = np.zeros((n, 2)); Y[l, y[l]] = 1; Y /= Y.sum(0); F = Y.copy()
    for _ in range(langkah): F = a * (H @ F) + (1 - a) * Y
    return F[:, 1] / np.maximum(F.sum(1), 1e-15)
# Vektor simpul: peluang bertemu dalam jalan acak sampai tiga langkah, diringkas dengan SVD
def kali(X): return (P @ X + P @ (P @ X) + P @ (P @ (P @ X))) / 3
a = np.random.default_rng(7); Q = np.linalg.qr(kali(a.normal(size=(n, 80))))[0]
for _ in range(3): Q = np.linalg.qr(kali(Q))[0]
V = Q[:, :64] / (np.linalg.norm(Q[:, :64], axis=1, keepdims=True) + 1e-12)
def vektor(l): return LogisticRegression(C=10, max_iter=2000, class_weight="balanced").fit(V[l], y[l]).predict_proba(V)[:, 1]
def derajat(l): return LogisticRegression().fit(np.log(k[l])[:, None], y[l]).predict_proba(np.log(k)[:, None])[:, 1]
print(f"simpul {n}, tautan {G.number_of_edges()}, kelas positif {y.mean():.3f}\n\nROC-AUC menurut bagian simpul yang berlabel\ncara                     0,1%     1%    10%    50%")
for nama, f in (("derajat saja", derajat), ("suara tetangga", suara), ("penyebaran label", sebar), ("vektor jalan acak", vektor)):
    h = []
    for b in (.001, .01, .1, .5):
        r = []
        for s in range(5):
            u = np.random.default_rng(s).permutation(n); l, t = u[:int(n * b)], u[n // 2:]; r.append(roc_auc_score(y[t], f(l)[t]))
        h.append(np.mean(r))
    print(f"{nama:<20}" + "".join(f"{x:7.3f}" for x in h))
u = np.random.default_rng(0).permutation(n); l, t = u[:n // 2], u[n // 2:]; s = sebar(l)
print("\nmenurut derajat simpul uji       1-2    3-10   11-50     >50")
for nama, q in (("suara tetangga", suara(l)), ("penyebaran label", s)):
    print(f"{nama:<28}" + "".join(f"{roc_auc_score(y[i], q[i]):8.3f}" for i in (t[(k[t] >= x) & (k[t] <= z)] for x, z in ((1, 2), (3, 10), (11, 50), (51, 1e9)))))
