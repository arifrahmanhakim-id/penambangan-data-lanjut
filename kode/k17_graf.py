"""Membangun jaringan barang dari nota, lalu mengukur sentralitas dan komunitasnya."""
import networkx as nx
import numpy as np
import polars as pl
from scipy.sparse import csr_matrix
from data_ritel import muat

def jaringan(d, kode, minimum=20, batas=2.0):
    """Tautan bila dua barang bersama sedikitnya `minimum` nota dan dua kali dugaan acak."""
    no = {k: i for i, k in enumerate(kode)}
    d = d.filter(pl.col("kode").is_in(kode)).select("nota", "kode").unique()
    nota = d["nota"].to_pandas().factorize()[0]
    B = csr_matrix((np.ones(d.height), (nota, [no[k] for k in d["kode"]])), (nota.max() + 1, len(kode)))
    C = (B.T @ B).toarray(); n = C.diagonal().copy(); np.fill_diagonal(C, 0)
    angkat = C * B.shape[0] / np.maximum(np.outer(n, n), 1)
    return (C >= minimum) & (angkat >= batas), C, angkat

if __name__ == "__main__":
    d = muat()
    nama = dict(d.group_by("kode").agg(pl.col("nama").mode().min()).iter_rows())
    kode = sorted(d["kode"].value_counts().filter(pl.col("count") >= 100)["kode"])
    A, C, angkat = jaringan(d, kode)
    G = nx.from_numpy_array(A)
    print(f"barang {len(kode)}, tautan {G.number_of_edges()}, kepadatan {nx.density(G):.4f}, tanpa tautan {nx.number_of_isolates(G)}")
    print(f"koefisien pengelompokan {nx.transitivity(G):.3f}, jaringan acak setara {nx.density(G):.3f}")
    laku = B = np.array([d.filter(pl.col('kode') == k).height for k in kode])
    der, pr, antara = (np.array([m[i] for i in range(len(kode))]) for m in (nx.degree_centrality(G), nx.pagerank(G), nx.betweenness_centrality(G, k=300, seed=7)))
    from scipy.stats import spearmanr
    print("korelasi peringkat dengan banyaknya nota: " + ", ".join(f"{n} {spearmanr(laku, v)[0]:.2f}" for n, v in (("derajat", der), ("PageRank", pr), ("antara", antara))))
    print("\nbarang dengan sentralitas antara tertinggi    antara  derajat   nota")
    for i in np.argsort(-antara)[:4]:
        print(f"{nama[kode[i]][:40]:<42} {antara[i]:9.3f} {G.degree(i):8d} {laku[i]:6d}")
    K = nx.community.louvain_communities(G, seed=7)
    K = sorted(K, key=len, reverse=True)
    print(f"\nkomunitas {sum(len(k) > 1 for k in K)}, modularitas {nx.community.modularity(G, K):.3f}")
    H = nx.double_edge_swap(G.copy(), 5 * G.number_of_edges(), 10 ** 7, seed=7)
    print(f"jaringan dengan derajat sama dan tautan diacak: modularitas {nx.community.modularity(H, nx.community.louvain_communities(H, seed=7)):.3f}")
    for k in K[:5]:
        wakil = sorted(k, key=lambda i: -G.degree(i))[:3]
        print(f"{len(k):4d} barang: " + "; ".join(nama[kode[i]][:22] for i in wakil))
