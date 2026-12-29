"""Bentuk jaringan sosial yang nyata: derajat, dunia kecil, homofili, dan kerapuhan."""
import networkx as nx
import numpy as np
from scipy.sparse.csgraph import connected_components, shortest_path
from data_github import muat
G, y = muat(); nx.set_node_attributes(G, dict(enumerate(y.tolist())), "jenis")
n, m = len(G), G.number_of_edges(); acak = np.random.default_rng(7)
A = nx.to_scipy_sparse_array(G, nodelist=range(n), format="csr", dtype=float); d = np.asarray(A.sum(1)).ravel().astype(int)
print(f"orang {n}, tautan {m}, kepadatan {2 * m / n / (n - 1):.5f}\nderajat rata-rata {d.mean():.1f}, tengah {np.median(d):.0f}, terbesar {d.max()}")
s = np.sort(d)[::-1]; print(f"1% orang teratas memegang {s[:n // 100].sum() / s.sum():.2f} dari semua ujung tautan")
print(f"rata-rata derajat teman {(A @ d / d).mean():.0f}; orang yang temannya lebih populer daripada dirinya {np.mean(A @ d / d > d):.2f}")
def bentuk(A, d):
    u = acak.choice(n, 60, replace=False); J = shortest_path(A, unweighted=True, indices=u); J = J[np.isfinite(J) & (J > 0)]
    T = np.asarray((A @ A).multiply(A).sum(1)).ravel()
    return T.sum() / (d * (d - 1)).sum(), J.mean(), np.quantile(J, 0.95)
R = nx.gnm_random_graph(n, m, seed=7); K = nx.Graph(nx.configuration_model(d.tolist(), seed=7)); K.remove_edges_from(nx.selfloop_edges(K))
print("\njaringan                 pengelompokan   jarak rata-rata   95% berjarak")
for nama, H in (("GitHub", G), ("acak penuh", R), ("acak, derajat sama", K)):
    B = nx.to_scipy_sparse_array(H, nodelist=range(n), format="csr", dtype=float); c, j, q = bentuk(B, np.asarray(B.sum(1)).ravel()); print(f"{nama:<24} {c:13.4f} {j:17.2f} {q:14.0f}")
e = np.array(G.edges()); p = y.mean(); a = np.mean(y[e[:, 0]] == y[e[:, 1]])
print(f"\npembelajaran mesin {p:.3f}; tautan sesama jenis {a:.3f}, bila acak menurut derajat", end=" "); w = d[y == 1].sum() / d.sum(); print(f"{w * w + (1 - w) ** 2:.3f}")
print(f"koefisien campuran {nx.attribute_assortativity_coefficient(G, 'jenis'):.3f}")
f = (A @ y) / d; print("bagian teman pembelajaran mesin   banyak orang   sesungguhnya")
for l, r in ((0, .001), (.001, .1), (.1, .3), (.3, .6), (.6, 1.01)): i = (f >= l) & (f < r); nama = "  tidak ada" if r < .01 else f"{l:5.1f} sampai {min(r, 1):3.1f}"; print(f"{nama:<16} {i.sum():29d} {y[i].mean():14.2f}")
print("\norang dihapus   acak: gugus terbesar   terpopuler dahulu")
for b in (0, .01, .05, .1, .2, .3):
    h = []
    for o in (acak.permutation(n), np.argsort(-d, kind="stable")): i = np.sort(o[int(b * n):]); h.append(np.bincount(connected_components(A[i][:, i])[1]).max() / n)
    print(f"{b:13.0%} {h[0]:22.2f} {h[1]:19.2f}")
K = nx.community.louvain_communities(G, seed=7); K.sort(key=len, reverse=True); print(f"\nLouvain: {sum(len(k) > 50 for k in K)} komunitas berisi lebih dari 50 orang, modularitas {nx.community.modularity(G, K):.3f}")
print("ukuran   bagian pembelajaran mesin"); [print(f"{len(k):6d} {y[list(k)].mean():22.2f}") for k in K[:8]]
