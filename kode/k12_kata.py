"""Sebaran kata: hukum Zipf, pertumbuhan kosakata, dan kata yang hanya muncul sekali."""
from collections import Counter
import numpy as np
from korpus import artikel, pecah
T = [w for t in artikel(8000)["text"] for w in pecah(t)]
C = Counter(T); F = np.array(sorted(C.values(), reverse=True))
print(f"kata {len(T)}, kosakata {len(C)}, muncul sekali {np.mean(F == 1):.3f}")
print("\nurutan   kata         banyaknya   urutan x bagian")
for r in (1, 2, 3, 10, 100, 1000, 10000):
    print(f"{r:6d}   {C.most_common(r)[-1][0]:<12} {F[r - 1]:9d} {r * F[r - 1] / len(T):17.3f}")
r = np.arange(10, 10001); s, _ = np.polyfit(np.log(r), np.log(F[9:10000]), 1); print(f"\nkemiringan log-log urutan 10 sampai 10000: {s:.2f}")
print("\nkata dibaca   kosakata"); M = [10 ** 4, 10 ** 5, 10 ** 6, len(T)]; V = [len(set(T[:m])) for m in M]
for m, v in zip(M, V): print(f"{m:11d} {v:10d}")
b, a = np.polyfit(np.log(M), np.log(V), 1); print(f"pangkat Heaps {b:.2f}")
A = np.cumsum(F) / len(T); print("\nbagian teks yang dicakup oleh 100, 1000, 10000 kata tersering:", *[f"{A[n - 1]:.2f}" for n in (100, 1000, 10000)])
