"""Aturan asosiasi dari nol: Apriori, kumpulan tertutup, ukuran aturan, dan kestabilannya pada tahun berikutnya."""
import time
from itertools import combinations
import numpy as np
import polars as pl
from data_ritel import muat

d = muat(); nama = dict(d.group_by("kode").agg(pl.col("nama").mode().min()).iter_rows())
def nota(d): return [frozenset(k) for k in d.group_by("nota", maintain_order=True).agg("kode")["kode"].to_list()]

def apriori(T, batas):
    """Kumpulan barang yang dimuat sedikitnya `batas` nota; nomor nota disimpan sebagai himpunan."""
    L = {}
    for t, s in enumerate(T):
        for b in sorted(s): L.setdefault((b,), set()).add(t)
    L = {k: v for k, v in L.items() if len(v) >= batas}; S, tahap = {k: len(v) for k, v in L.items()}, [(1, len({b for s in T for b in s}), len(L))]
    while L:
        K, baru, calon = sorted(L), {}, 0
        for i, a in enumerate(K):
            for b in K[i + 1:]:
                if a[:-1] != b[:-1]: break
                c = a + b[-1:]
                if all(x in L for x in combinations(c, len(c) - 1)):        # semua bagiannya harus sering
                    calon += 1; v = L[a] & L[b]
                    if len(v) >= batas: baru[c] = v
        if calon: tahap.append((len(K[0]) + 1, calon, len(baru)))
        L = baru; S |= {k: len(v) for k, v in L.items()}
    return S, tahap

if __name__ == "__main__":
    kecil = [frozenset(x.split()) for x in ("roti susu", "roti selai susu", "roti selai", "susu teh", "roti selai susu teh")]
    print("contoh kecil, sedikitnya 3 nota:", ", ".join(f"{'+'.join(k)} {n}" for k, n in apriori(kecil, 3)[0].items()))
    T = nota(d); n = len(T); t0 = time.time(); S, tahap = apriori(T, int(n * .01))
    print(f"\nnota {n}, dukungan minimum 1% atau {int(n * .01)} nota, {time.time() - t0:.0f} detik\npanjang   calon diperiksa   sering")
    for p, c, s in tahap: print(f"{p:7d} {c:17d} {s:8d}")
    F = {frozenset(k): v for k, v in S.items()}; atas = {}
    for k in F:
        for b in k:
            if len(k) > 1: atas.setdefault(k - {b}, []).append(F[k])
    print(f"kumpulan sering {len(F)}, tertutup {sum(all(v < F[k] for v in atas.get(k, [])) for k in F)}, maksimal {sum(k not in atas for k in F)}")
    def aturan(S, n):
        for k, s in S.items():
            for b in k if len(k) > 1 else ():
                a = k - {b}
                if a in S and frozenset([b]) in S: yield a, b, s / n, s / S[a], s * n / S[a] / S[frozenset([b])]
    R = [r for r in aturan(F, n) if r[3] >= .3]
    tulis = lambda a: " + ".join(nama[x][:24] for x in sorted(a))
    print(f"\naturan dengan keyakinan 0,3 atau lebih: {len(R)}\nangkat menurut kelompok: " + ", ".join(f"{q}% {np.percentile([r[4] for r in R], q):.1f}" for q in (0, 25, 50, 75, 100)))
    for judul, u in (("angkat terkecil", 4), ("angkat terbesar", -4)):
        print(f"\n{judul:<54} dukungan  keyakinan  angkat"); lihat = 0
        for r in sorted((r for r in R if len(r[0]) == 1), key=lambda r: (round(r[4] * (1 if u > 0 else -1), 9), tulis(r[0]), nama[r[1]]))[:3]: print(f"{tulis(r[0])[:24]:<24} -> {nama[r[1]][:25]:<26} {r[2]:8.3f} {r[3]:10.2f} {r[4]:7.1f}")
    w = d["waktu"].min(); T1, T2 = nota(d.filter(pl.col("waktu") < pl.datetime(2010, 12, 1))), nota(d.filter(pl.col("waktu") >= pl.datetime(2010, 12, 1)))
    A = {frozenset(k): v for k, v in apriori(T1, int(len(T1) * .01))[0].items()}; Q = [r for r in aturan(A, len(T1)) if r[3] >= .3]
    def ulang(a, b): ada = [t for t in T2 if a <= t]; return (np.mean([b in t for t in ada]) if ada else np.nan), len(ada)
    H = [(r[3], *ulang(r[0], r[1])) for r in Q]; k = np.array([(a, b) for a, b, m in H if m >= 50])
    print(f"\naturan dari tahun pertama {len(Q)}, bagian kirinya masih muncul di 50 nota tahun kedua {len(k)}\nkeyakinan rata-rata tahun pertama {k[:, 0].mean():.2f}, tahun kedua {k[:, 1].mean():.2f}; turun lebih dari separuh {np.mean(k[:, 1] < k[:, 0] / 2):.2f}")
