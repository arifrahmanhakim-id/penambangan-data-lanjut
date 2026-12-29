"""Seberapa pasti pencari lebih baik, kapan menolak menjawab, dan pencarian lewat jaringan tetangga."""
import heapq
import numpy as np
from sklearn.metrics import roc_auc_score
from bahasa import peringkat, vektor
from k14_cari import SOAL, bm, nomor, semua, teks
from tanya_uu import TANPA_JAWABAN

T = [s[0] for s in SOAL] + list(TANPA_JAWABAN); Q = vektor(T); pasal = [s[1] for s in SOAL]
S = [semua(t, q) for t, q in zip(T, Q)]; cara = list(S[0])
rr = {c: np.array([1 / (1 + np.flatnonzero(nomor[np.argsort(-S[i][c], kind="stable")] == p)[0]) for i, p in enumerate(pasal)]) for c in cara}

a = np.random.default_rng(7); I = a.integers(0, len(pasal), (10000, len(pasal)))
print("selisih MRR terhadap pencarian kata   rata-rata   selang 95%")
for c in cara[1:]:
    beda = rr[c] - rr[cara[0]]; b = beda[I].mean(1)
    print(f"{c:<37} {beda.mean():9.3f}   [{np.quantile(b, .025):.3f}; {np.quantile(b, .975):.3f}]")
beda = rr[cara[4]] - rr[cara[2]]; b = beda[I].mean(1)
print(f"peringkat ulang terhadap penggalan    {beda.mean():9.3f}   [{np.quantile(b, .025):.3f}; {np.quantile(b, .975):.3f}]")

ada = np.arange(len(T)) < len(SOAL); ukur = {"BM25 tertinggi": [s[cara[0]].max() for s in S],
    "kosinus tertinggi": [s[cara[2]].max() for s in S], "pemeringkat ulang tertinggi": [s[cara[4]].max() for s in S]}
print(f"\n{ada.sum()} pertanyaan berjawaban, {(~ada).sum()} tanpa jawaban\nbila 90% pertanyaan berjawaban diloloskan\nskor sebagai tanda         ROC-AUC   tanpa jawaban ditolak")
for n, v in ukur.items():
    v = np.array(v); print(f"{n:<28} {roc_auc_score(ada, v):.3f} {(v[~ada] < np.quantile(v[ada], .1)).mean():20.2f}")

d = np.load("../data/vektor_skipgram.npz")["vektor"].astype(np.float32)[:20000]; X = d / np.linalg.norm(d, axis=1, keepdims=True); n = len(X)
def tautan(k=12, jauh=4):
    """Setiap vektor ditautkan ke tetangga terdekat dan beberapa simpul undian."""
    N = [set() for _ in range(n)]
    for i in range(0, n, 1000):
        for j, t in enumerate(np.argpartition(-(X[i:i + 1000] @ X.T), k + 1, 1)[:, :k + 1], i): N[j] |= set(t.tolist()) - {j}
    for i in range(n): N[i] |= set(a.integers(0, n, jauh).tolist())
    for i in range(n):
        for j in list(N[i]): N[j].add(i)
    return [np.array(list(v)) for v in N]

def telusuri(q, N, lebar, mulai=0):
    """Selalu melangkah dari simpul terdekat yang belum dibuka."""
    s = float(X[mulai] @ q); lihat = {mulai}
    antre = [(-s, mulai)]; baik = [(s, mulai)]
    while antre:
        t, i = heapq.heappop(antre)
        if len(baik) == lebar and -t < baik[0][0]: break
        baru = [j for j in N[i].tolist() if j not in lihat]; lihat.update(baru)
        for s, j in zip((X[baru] @ q).tolist() if baru else [], baru):
            if len(baik) < lebar or s > baik[0][0]:
                heapq.heappush(antre, (-s, j)); heapq.heappush(baik, (s, j))
                if len(baik) > lebar: heapq.heappop(baik)
    return [j for _, j in sorted(baik, reverse=True)], len(lihat)

uji = a.choice(n, 200, False); benar = [set(np.argpartition(-(X @ X[i]), 10)[:10].tolist()) for i in uji]
print(f"\nvektor {n}, setiap simpul ditautkan ke 12 tetangga dan 4 simpul undian\nlebar pencarian   vektor diperiksa   bagian   sepuluh teratas ditemukan")
N = tautan()
for lebar in (10, 40, 160):
    H = [telusuri(X[i], N, lebar) for i in uji]
    print(f"{lebar:<17} {np.mean([h[1] for h in H]):16.0f} {np.mean([h[1] for h in H]) / n:8.3f} {np.mean([len(set(h[0][:10]) & b) / 10 for h, b in zip(H, benar)]):20.3f}")
