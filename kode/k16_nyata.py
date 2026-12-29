"""Memeriksa apakah komunitas melebihi kebetulan, mantap, dan tidak menyembunyikan kelompok kecil"""
import networkx as nx
import numpy as np
from sklearn.metrics import adjusted_rand_score as ari
from data_github import muat

Q, L = nx.community.modularity, nx.community.louvain_communities
def label(K, n): z = np.zeros(n, int); [z.__setitem__(list(k), i) for i, k in enumerate(K)]; return z
def acak(G, benih):
    """Jaringan dengan derajat setiap simpul dipertahankan, pasangannya diundi."""
    derajat = [d for _, d in G.degree()]
    H = nx.Graph(nx.configuration_model(derajat, seed=benih))
    H.remove_edges_from(nx.selfloop_edges(H)); return H
a = np.random.default_rng(7); print("modularitas tertinggi pada jaringan tanpa kelompok sama sekali, 500 simpul\nderajat rata-rata   modularitas   banyak komunitas")
for d in (3, 6, 12, 24): h = [(Q(H, K), len([k for k in K if len(k) > 2])) for H in (nx.gnm_random_graph(500, 250 * d, seed=s) for s in range(5)) for K in [L(H, seed=7)]]; print(f"{d:17d} {np.mean([x[0] for x in h]):13.3f} {np.mean([x[1] for x in h]):18.1f}")
print("\ncincin kelompok kecil berisi 5 orang yang saling mengenal\nbanyak kelompok   ditemukan   Q temuan   Q kelompok asli   ditemukan bila resolusi 4")
for k in (10, 20, 40, 80):
    G = nx.ring_of_cliques(k, 5); K = L(G, seed=7); asli = [set(range(i * 5, i * 5 + 5)) for i in range(k)]; print(f"{k:15d} {len(K):11d} {Q(G, K):10.3f} {Q(G, asli):17.3f} {len(L(G, resolution=4, seed=7)):20d}")
G, y = muat(); C = nx.convert_node_labels_to_integers(nx.k_core(G, 10)); n = len(C); print(f"\ninti jaringan GitHub, sedikitnya 10 hubungan: {n} orang, {C.number_of_edges()} tautan")
Z = [L(C, seed=s) for s in range(6)]; q = [Q(C, K) for K in Z]; A = [L(H, seed=7) and Q(H, L(H, seed=7)) for H in (acak(C, s) for s in range(5))]
print(f"modularitas asli {np.mean(q):.3f}, jaringan acak berderajat sama {np.mean(A):.3f} (simpangan {np.std(A, ddof=1):.4f}), z = {(np.mean(q) - np.mean(A)) / np.std(A, ddof=1):.0f}")
z = np.array([label(K, n) for K in Z]); p = [ari(z[i], z[j]) for i in range(6) for j in range(i)]; print(f"kecocokan antara enam undian: rata-rata {np.mean(p):.3f}, terendah {min(p):.3f}")
i, j = a.integers(n, size=(2, 200000)); s = (z[:, i] == z[:, j]).mean(0); e = np.array(C.edges()); t = (z[:, e[:, 0]] == z[:, e[:, 1]]).mean(0)
print(f"pasangan yang selalu sekelompok atau selalu terpisah {np.mean((s == 0) | (s == 1)):.3f}; di antara yang bertautan {np.mean((t == 0) | (t == 1)):.3f}")
