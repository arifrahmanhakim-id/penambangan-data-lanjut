"""Peta proses sebagai model: kelengkapan, ketepatan, dan jarak setiap kasus ke jalur baku."""
from collections import Counter
import numpy as np
from data_layanan import muat

d = muat(); UJI = {"Uji leukosit", "Uji CRP", "Uji laktat"}
J = {k: ["Mulai"] + [x for x in g if x not in UJI] + ["Selesai"] for k, g in d.group_by("kasus", maintain_order=True).agg("kegiatan").iter_rows()}
K = sorted(J, key=str); a = np.random.default_rng(7); a.shuffle(K); latih, uji = K[:700], K[700:]
E = Counter(p for k in latih for p in zip(J[k], J[k][1:]))
langkah = [p for k in uji for p in zip(J[k], J[k][1:])]
print(f"kasus latih {len(latih)}, kasus uji {len(uji)}, langkah uji {len(langkah)}\n")
print("panah dipakai bila   panah   langkah terjelaskan   kasus utuh   cabang per kegiatan")
for batas in (1, 5, 20, 50, 100):
    M = {p for p, n in E.items() if n >= batas}; asal = Counter(x for x, _ in M); bobot = Counter(x for x, _ in langkah)
    utuh = np.mean([all(p in M for p in zip(J[k], J[k][1:])) for k in uji])
    print(f"{batas:12d} kali {len(M):10d} {np.mean([p in M for p in langkah]):21.3f} {utuh:12.3f} {sum(asal[x] * n for x, n in bobot.items()) / len(langkah):21.1f}")

def selaras(jalur, baku):
    """Biaya terkecil dan langkahnya: cocok 0, kegiatan tambahan 1, kegiatan terlewat 1."""
    n, m = len(jalur), len(baku); D = np.add.outer(np.arange(n + 1), np.arange(m + 1)); L = []
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] if jalur[i - 1] == baku[j - 1] else 99)
    i, j = n, m
    while i or j:
        if i and j and jalur[i - 1] == baku[j - 1] and D[i, j] == D[i - 1, j - 1]: i, j = i - 1, j - 1
        elif i and D[i, j] == D[i - 1, j] + 1: i -= 1; L.append(("tambahan", jalur[i]))
        else: j -= 1; L.append(("terlewat", baku[j]))
    return D[n, m], L
BAKU = ["Pendaftaran IGD", "Triase", "Triase sepsis", "Cairan infus", "Antibiotik infus", "Masuk ruang rawat", "Pulang A"]
c = selaras(list("DTAC"), list("DTCA")); print(f"\ncontoh DTAC terhadap DTCA: biaya {c[0]}, " + ", ".join(f"{x} {j}" for j, x in c[1]))
H = [selaras(J[k][1:-1], BAKU) for k in K]; biaya = np.array([h[0] for h in H]); cocok = np.array([1 - h[0] / (len(J[k]) - 2 + len(BAKU)) for h, k in zip(H, K)])
print(f"kasus tanpa penyimpangan {np.mean(biaya == 0):.3f}, penyimpangan rata-rata {biaya.mean():.1f}, kesesuaian rata-rata {cocok.mean():.3f}")
print("\npenyimpangan tersering                 kasus")
for (j, x), n in Counter(p for h in H for p in set(h[1])).most_common(7): print(f"{j:<10} {x:<25} {n:6d}")
