"""Meringkas artikel dengan memilih kalimat, lalu membandingkannya dengan paragraf pembuka"""
import re
import numpy as np
from bahasa import vektor
from korpus import artikel, pecah

def kalimat(t): return [k.strip() for k in re.split(r"(?<=[.!?])\s+(?=[A-Z])", t.replace("\n", " ")) if 8 <= len(pecah(k)) <= 45]
def pusat(S, d=.85, putaran=50):
    """PageRank pada graf kalimat; bobot tautan = kemiripan."""
    S = S.copy(); np.fill_diagonal(S, 0)
    P = S / S.sum(1, keepdims=True).clip(1e-9)
    r = np.full(len(S), 1 / len(S))
    for _ in range(putaran): r = (1 - d) / len(S) + d * r @ P
    return r
def tumpang(K):
    """Kata yang sama dibagi jumlah logaritma panjang kedua kalimat."""
    W = [set(pecah(k)) for k in K]; return np.array([[len(a & b) / (np.log(len(a)) + np.log(len(b))) for b in W] for a in W])
def beragam(r, S, n, lam=.7):
    """Memilih kalimat yang penting tetapi tidak mengulang yang sudah dipilih."""
    r = (r - r.min()) / (r.max() - r.min() + 1e-12); ambil = []
    while len(ambil) < n:
        nilai = [lam * r[i] - (1 - lam) * max((S[i, j] for j in ambil), default=0) if i not in ambil else -9 for i in range(len(r))]; ambil.append(int(np.argmax(nilai)))
    return ambil
def rouge(ringkas, acuan, n):
    f = lambda t: [tuple(t[i:i + n]) for i in range(len(t) - n + 1)]; from collections import Counter
    a, b = Counter(f(pecah(ringkas))), Counter(f(pecah(acuan))); s = sum((a & b).values()); p, r = s / max(sum(a.values()), 1), s / max(sum(b.values()), 1); return 2 * p * r / max(p + r, 1e-9)

d = artikel(400, 4000); D = []
for judul, t in d.iter_rows():
    isi = [p for p in t.split("\n") if len(p) > 80]
    if len(isi) < 4: continue
    acuan, K = " ".join(kalimat(isi[0])), kalimat(" ".join(isi[1:]))[:25]
    if len(pecah(acuan)) >= 35 and len(K) >= 15: D.append((judul, acuan, K))
D = D[:60]; print(f"artikel {len(D)}, kalimat isi tengah {np.median([len(k) for _, _, k in D]):.0f}, panjang acuan tengah {np.median([len(pecah(a)) for _, a, _ in D]):.0f} kata")
V = vektor([k for _, _, K in D for k in K], "passage: "); batas = np.cumsum([0] + [len(K) for _, _, K in D]); a = np.random.default_rng(7); H = {}; ulang = {}
for u, (judul, acuan, K) in enumerate(D):
    v = V[batas[u]:batas[u + 1]]; S = v @ v.T; Sk = (S - S.min()) / (S.max() - S.min()); T = tumpang(K); m = v.mean(0)
    pilih = {"tiga kalimat acak": a.choice(len(K), 3, replace=False), "tiga kalimat pertama": range(3), "terpanjang": np.argsort([-len(k) for k in K])[:3],
             "TextRank, kata yang sama": np.argsort(-pusat(T))[:3], "terdekat ke rata-rata vektor": np.argsort(-(v @ m))[:3], "terdekat, dibuat beragam": beragam(v @ m, Sk, 3)}
    g = []                                                   # batas atas: dipilih dengan melihat acuan
    while len(g) < 3: g.append(max((i for i in range(len(K)) if i not in g), key=lambda i: rouge(" ".join(K[j] for j in [*g, i]), acuan, 1)))
    pilih["dipilih dengan melihat acuan"] = g
    for n, p in pilih.items():
        p = sorted(p); r = " ".join(K[i] for i in p); H.setdefault(n, []).append((rouge(r, acuan, 1), rouge(r, acuan, 2), len(pecah(r)))); ulang.setdefault(n, []).append(np.mean([S[i, j] for i in p for j in p if i < j]))
print("\npemilih tiga kalimat              ROUGE-1  ROUGE-2   kata   kemiripan antarkalimat")
for n, h in H.items(): h = np.array(h); print(f"{n:32s} {h[:, 0].mean():8.3f} {h[:, 1].mean():8.3f} {h[:, 2].mean():6.0f} {np.mean(ulang[n]):12.3f}")
x, y = (np.array(H[n])[:, 0] for n in ("terdekat ke rata-rata vektor", "tiga kalimat pertama")); b = (x - y)[a.integers(len(D), size=(10000, len(D)))].mean(1)
print(f"\nselisih ROUGE-1 vektor terhadap kalimat pertama {(x - y).mean():+.3f}, selang 95% [{np.quantile(b, .025):+.3f}; {np.quantile(b, .975):+.3f}]")
