"""Ukuran jaringan pada klub karate Zachary yang berisi 34 orang."""
import networkx as nx
import numpy as np
G = nx.karate_club_graph(); nx.set_edge_attributes(G, 1, "weight"); n = len(G)
print(f"orang {n}, tautan {G.number_of_edges()}, kepadatan {nx.density(G):.3f}, jarak rata-rata {nx.average_shortest_path_length(G):.2f}, diameter {nx.diameter(G)}")
print(f"koefisien pengelompokan rata-rata {nx.average_clustering(G):.3f}, transitivitas {nx.transitivity(G):.3f}")
D, B = nx.degree_centrality(G), nx.betweenness_centrality(G)
C, E = nx.closeness_centrality(G), nx.eigenvector_centrality(G)
L = nx.constraint(G)
print("\norang   derajat   antara   kedekatan   eigenvektor   kendala")
for i in sorted(G, key=lambda i: -B[i])[:7]: print(f"{i + 1:<7} {G.degree(i):7d} {B[i]:8.3f} {C[i]:11.3f} {E[i]:13.3f} {L[i]:9.3f}")
J = [set(k) for k in (lambda g: next(g))(nx.community.girvan_newman(G))]
asli = np.array([G.nodes[i]["club"] == "Mr. Hi" for i in G])
def cocok(K): h = np.array([i in K[0] for i in G]); return max((h == asli).sum(), (h != asli).sum())
print(f"\nGirvan-Newman: ukuran {sorted(map(len, J))}, cocok dengan perpecahan nyata {cocok(J)} dari {n}")
w = nx.fiedler_vector(G, seed=7); S = [{i for i in G if w[i] > 0}, {i for i in G if w[i] <= 0}]
print(f"Belah spektral: ukuran {sorted(map(len, S))}, cocok {cocok(S)} dari {n}")
M = nx.community.louvain_communities(G, seed=7); print(f"Louvain: {len(M)} komunitas, modularitas {nx.community.modularity(G, M):.3f}; dua kubu nyata {nx.community.modularity(G, [set(np.flatnonzero(asli)), set(np.flatnonzero(~asli))]):.3f}")
