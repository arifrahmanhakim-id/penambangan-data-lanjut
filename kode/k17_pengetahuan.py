"""Melengkapi graf pengetahuan sebuah silsilah dengan tiga cara memberi vektor pada hubungan"""
import numpy as np
import torch

a = np.random.default_rng(7); torch.set_num_threads(2); T, orang, tua = [], 0, {}
for keluarga in range(40):                                   # tiga turunan dalam setiap keluarga
    kakek, nenek = orang, orang + 1; orang += 2; T.append((kakek, "pasangan", nenek)); anak = []
    for _ in range(a.integers(2, 5)):
        x, m = orang, orang + 1; orang += 2; anak.append(x); T.append((x, "pasangan", m)); tua[x] = (kakek, nenek); cucu = []
        for _ in range(a.integers(1, 4)): c = orang; orang += 1; tua[c] = (x, m); cucu.append(c)
        T += [(c, "saudara", d) for i, c in enumerate(cucu) for d in cucu[:i]]
    T += [(c, "saudara", d) for i, c in enumerate(anak) for d in anak[:i]]
T += [(q, "orang tua dari", c) for c, p in tua.items() for q in p] + [(g, "kakek/nenek dari", c) for c, p in tua.items() for q in p if q in tua for g in tua[q]]
R = ["pasangan", "saudara", "orang tua dari", "kakek/nenek dari"]; T = {(h, R.index(r), t) for h, r, t in T}; T |= {(t, r, h) for h, r, t in T if r < 2}
S = np.array(sorted(T)); n = orang; pasang = np.array([[min(h, t), r, max(h, t)] if r < 2 else [h, r, t] for h, r, t in S]); u, inv = np.unique(pasang, axis=0, return_inverse=True); uji = (a.random(len(u)) < .1)[inv.ravel()]
print(f"orang {n}, keterangan {len(S)}, disembunyikan {uji.sum()}: " + ", ".join(f"{r} {(uji & (S[:, 1] == i)).sum()}" for i, r in enumerate(R)))
X = torch.tensor(S[~uji])
class Model(torch.nn.Module):
    def __init__(s, cara, dim=64): super().__init__(); s.cara = cara; s.E = torch.nn.Embedding(n, dim); s.R = torch.nn.Embedding(4, dim); [torch.nn.init.normal_(w.weight, std=.3) for w in (s.E, s.R)]
    def skor(s, h, r):
        """Skor semua orang sebagai pasangan dari h melalui hubungan r."""
        e, w, E = s.E(h), s.R(r), s.E.weight
        if s.cara == "TransE": return 6 - torch.cdist(e + w, E, p=1) / 4
        if s.cara == "DistMult": return (e * w) @ E.T
        a, b = e.chunk(2, 1); c, d = w.chunk(2, 1)              # ComplEx
        return torch.cat([a * c - b * d, a * d + b * c], 1) @ E.T
def latih(cara, benih=7, putaran=300):
    torch.manual_seed(benih); m = Model(cara); o = torch.optim.Adam(m.parameters(), .01); Y = torch.zeros(4 * n, n); Y[X[:, 0] * 4 + X[:, 1], X[:, 2]] = 1; K = torch.unique(X[:, 0] * 4 + X[:, 1])
    for _ in range(putaran):
        k = K[torch.randperm(len(K))[:512]]; z = m.skor(k // 4, k % 4); rugi = torch.nn.functional.binary_cross_entropy_with_logits(z, Y[k], pos_weight=torch.tensor(20.)) + 1e-3 * (m.E.weight ** 2).mean() * 64; o.zero_grad(); rugi.backward(); o.step()
    return m
ada = {}; [ada.setdefault((h, r), set()).add(t) for h, r, t in S.tolist()]
def nilai(m):
    """Urutan jawaban benar setelah jawaban benar lain disingkirkan."""
    P = [];
    with torch.no_grad():
        for h, r, t in S[uji].tolist(): z = m.skor(torch.tensor([h]), torch.tensor([r]))[0].numpy().copy(); s = z[t]; z[list(ada[h, r])] = -1e9; z[h] = -1e9; P.append(1 + (z > s).sum())
    return np.array(P)
r = S[uji][:, 1]; print("\nbagian jawaban benar pada urutan pertama\nmodel        semua   MRR   " + "   ".join(R)); M = {}
for c in ("TransE", "DistMult", "ComplEx"):
    M[c] = latih(c); p = nilai(M[c]); print(f"{c:10s} {(p == 1).mean():7.3f} {(1 / p).mean():5.3f} " + " ".join(f"{(p[r == i] == 1).mean():{len(R[i]) + 2}.3f}" for i in range(4)))
latihan = {(h, q): set() for h, q in ada}; [latihan[h, q].add(t) for h, q, t in S[~uji].tolist()]; benar = []
for h, q, t in S[uji & (S[:, 1] == 3)].tolist(): benar.append(any(t in latihan.get((c, 2), ()) for c in latihan.get((h, 2), ())))
print(f"\naturan orang tua dari orang tua: menjawab {np.mean(benar):.3f} hubungan kakek/nenek yang disembunyikan"); m = M["TransE"]; w = m.R.weight.detach().numpy()
print("panjang vektor hubungan TransE  " + ", ".join(f"{x} {np.abs(w[i]).mean():.2f}" for i, x in enumerate(R)))
q = S[(S[:, 1] == 2) & ~uji][:300]; print("arah yang dibalik dianggap benar (skor balik >= skor asli)"); v = lambda m, h, t: m.skor(torch.tensor(h), torch.full((len(h),), 2))[range(len(h)), t].detach().numpy()
for c, m in M.items(): print(f"{c:10s} orang tua dari {(v(m, q[:, 2], q[:, 0]) >= v(m, q[:, 0], q[:, 2])).mean():.3f}")
