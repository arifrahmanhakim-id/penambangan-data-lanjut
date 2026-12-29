"""Memperluas pertanyaan dengan kata dan vektor dari hasil pencarian pertama"""
from collections import Counter
import numpy as np
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from bahasa import vektor
from k14_cari import SOAL, V, bm, gabung, kata, nomor, teks

buang = set(StopWordRemoverFactory().get_stop_words()) | {"ayat", "pasal", "huruf", "dimaksud", "sebagaimana", "pribadi", "data", "1", "2", "3", "4"}
Q = vektor([s[0] for s in SOAL]); N = len(teks)
def bobot(k): return np.log(1 + (N - bm.df[k] + .5) / (bm.df[k] + .5))
def berbobot(q):
    """BM25 dengan bobot untuk setiap kata pertanyaan."""
    r = np.zeros(N)
    for k, b in q.items():
        if k in bm.df: f = np.array([d.count(k) for d in bm.D]); r += b * bobot(k) * f * (bm.k + 1) / (f + bm.k * (1 - bm.b + bm.b * np.array([len(d) for d in bm.D]) / bm.rata))
    return r
def perluas(tanya, dokumen, banyak=10, lam=.5):
    """Kata baru diambil dari dokumen teratas, lalu dicampur dengan kata asli."""
    c = Counter()
    for i in dokumen:
        for k, f in Counter(bm.D[i]).items():
            if k not in buang and len(k) > 3: c[k] += f / len(bm.D[i]) * bobot(k)
    baru = c.most_common(banyak); s = sum(v for _, v in baru)
    asli = Counter(kata(tanya)); m = sum(asli.values())
    q = {k: (1 - lam) * f / m for k, f in asli.items()}
    for k, v in baru: q[k] = q.get(k, 0) + lam * v / s
    return q, [k for k, _ in baru]
urut = lambda s: np.argsort(-s, kind="stable"); H = {}
for (t, p, _), q in zip(SOAL, Q):
    s, v = bm.skor(t), V @ q; o, w = urut(s), urut(v); benar = int(np.flatnonzero(nomor == p)[0]); R = {"kata asli": s}
    for m in (1, 3, 5): R[f"kata + {m} dokumen teratas"] = berbobot(perluas(t, o[:m])[0])
    R["kata + 3 dokumen dari vektor"] = berbobot(perluas(t, w[:3])[0]); R["kata + dokumen yang benar"] = berbobot(perluas(t, [benar])[0]); R["vektor asli"] = v
    for b in (.25, 1.): z = q + b * V[w[:3]].mean(0); R[f"vektor + 3 teratas, bobot {b:.2f}"] = V @ z
    R["gabungan kata dan vektor"] = gabung(s, v); R["gabungan, keduanya diperluas"] = gabung(R["kata + 3 dokumen dari vektor"], R["vektor + 3 teratas, bobot 0.25"])
    for k, x in R.items(): H.setdefault(k, []).append(1 + int(np.flatnonzero(urut(x) == benar)[0]))
if __name__ == "__main__":
    print(f"pertanyaan {len(SOAL)}, pasal {N}\n\npertanyaan yang dipakai             urutan 1  tiga teratas    MRR   membaik  memburuk"); H = {k: np.array(v) for k, v in H.items()}
    for k, r in H.items(): d = H["vektor asli" if k.startswith("vektor") else "gabungan kata dan vektor" if k.startswith("gabungan") else "kata asli"]; print(f"{k:34s} {(r == 1).mean():9.3f} {(r <= 3).mean():13.3f} {(1 / r).mean():6.3f} {(r < d).sum():9d} {(r > d).sum():9d}")
    r0, r1 = H["kata asli"], H["kata + 3 dokumen teratas"]; print("\nkata tambahan dari tiga dokumen teratas")
    for judul, i in (("paling tertolong", int(np.argmax(np.log(r0 / r1)))), ("paling dirugikan", int(np.argmin(np.log(r0 / r1))))): t = SOAL[i][0]; print(f"{judul}, urutan {r0[i]} menjadi {r1[i]}: {t}\n   + {', '.join(perluas(t, urut(bm.skor(t))[:3])[1][:7])}")
