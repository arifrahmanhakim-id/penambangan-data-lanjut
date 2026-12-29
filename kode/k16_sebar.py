"""Penyebaran kabar di jaringan dan pemilihan orang yang pertama kali diberi tahu."""
import networkx as nx
import numpy as np
from data_github import muat
G, y = muat(); n = len(G); A = nx.to_scipy_sparse_array(G, nodelist=range(n), format="csr"); t, u = A.indptr, A.indices; d = np.diff(t); acak = np.random.default_rng(7)
def sebar(awal, p, a):
    """Setiap orang yang tahu memberi tahu tiap teman sekali dengan peluang p."""
    tahu = np.zeros(n, bool); tahu[awal] = True; baru = np.asarray(awal); L = [len(baru)]
    while len(baru):
        c = np.concatenate([u[t[i]:t[i + 1]] for i in baru]); c = np.unique(c[a.random(len(c)) < p]); baru = c[~tahu[c]]; tahu[baru] = True; L.append(len(baru))
    return tahu.sum(), L
print("peluang diteruskan   dimulai 1 orang acak: rata-rata   menyebar luas (>1%)")
for p in (.002, .005, .01, .02, .05):
    h = np.array([sebar([acak.integers(n)], p, acak)[0] for _ in range(300)]); print(f"{p:18.3f} {h.mean():33.0f} {np.mean(h > n / 100):21.2f}")
print(f"ambang kasar <k>/(<k^2>-<k>) = {d.mean() / ((d ** 2.).mean() - d.mean()):.4f}")
core = nx.core_number(G); pr = nx.pagerank(G); o = lambda s: np.argsort(-np.array([s[i] for i in range(n)]), kind="stable")
der = np.argsort(-d, kind="stable")
def sebaran(k):
    pilih, tutup = [], np.zeros(n, bool)
    for i in der:
        if not tutup[i]: pilih.append(i); tutup[u[t[i]:t[i + 1]]] = True
        if len(pilih) == k: return pilih
def teman(k): a = np.random.default_rng(7); return list({int(a.choice(u[t[i]:t[i + 1]])) for i in a.choice(n, k, replace=False)})
C = {"acak": lambda k: acak.choice(n, k, replace=False), "teman dari orang acak": teman, "derajat tertinggi": lambda k: der[:k], "PageRank tertinggi": lambda k: o(pr)[:k], "inti terdalam": lambda k: o(core)[:k], "derajat, tidak berteman": sebaran}
print("\nrata-rata orang yang tahu, peluang 0.005   10 orang pertama   100 orang pertama")
for nama, f in C.items(): print(f"{nama:<42} {np.mean([sebar(f(10), .005, acak)[0] for _ in range(100)]):16.0f} {np.mean([sebar(f(100), .005, acak)[0] for _ in range(100)]):19.0f}")
L = np.array([(lambda l: l + [0] * (30 - len(l)))(sebar(der[:10], .02, acak)[1])[:12] for _ in range(50)]).mean(0); print("\norang baru di setiap langkah, peluang 0.02:\n" + " ".join(f"{v:.0f}" for v in L))
