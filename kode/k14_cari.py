"""Pencarian kata, pencarian vektor, gabungan keduanya, dan pemeringkatan ulang."""
import re
import numpy as np
from bahasa import peringkat, vektor
from data_uu import muat
from tanya_uu import SOAL

P = muat(); nomor = np.array(list(P)); teks = list(P.values())
def kata(t): return re.findall(r"[a-z0-9]+", t.lower())
class BM25:
    """Pencarian kata dengan pembobotan kelangkaan dan panjang teks."""
    def __init__(s, D, k=1.5, b=0.75):
        s.D = [kata(t) for t in D]; s.k, s.b, s.rata = k, b, np.mean([len(d) for d in s.D])
        s.df = {}
        for d in s.D:
            for w in set(d): s.df[w] = s.df.get(w, 0) + 1
    def skor(s, tanya):
        r = np.zeros(len(s.D))
        for w in kata(tanya):
            if w in s.df:
                idf = np.log(1 + (len(s.D) - s.df[w] + 0.5) / (s.df[w] + 0.5)); f = np.array([d.count(w) for d in s.D])
                r += idf * f * (s.k + 1) / (f + s.k * (1 - s.b + s.b * np.array([len(d) for d in s.D]) / s.rata))
        return r
def gabung(*skor, c=60):
    """Reciprocal rank fusion: hanya urutannya yang dipakai, bukan besar skornya."""
    return sum(1 / (c + 1 + np.argsort(np.argsort(-s, kind="stable"), kind="stable")) for s in skor)
def ulang(tanya, skor, banyak=10):
    """Sepuluh teratas dibaca ulang berpasangan dengan pertanyaannya."""
    a = np.argsort(-skor, kind="stable")[:banyak]; r = np.full(len(teks), -1e9); r[a] = peringkat(tanya, [teks[i] for i in a]); return r

bm, V = BM25(teks), vektor(teks, "passage: ")
penggal = [(i, " ".join(t.split()[j:j + 60])) for i, t in enumerate(teks) for j in range(0, max(1, len(t.split()) - 15), 45)]
VP, asal = vektor([t for _, t in penggal], "passage: "), np.array([i for i, _ in penggal])
def skor_penggal(q):
    s = VP @ q; return np.array([s[asal == i].max() for i in range(len(teks))])
def semua(tanya, q):
    a, b, c = bm.skor(tanya), V @ q, skor_penggal(q); g = gabung(a, c)
    return {"kata (BM25)": a, "vektor, satu pasal utuh": b, "vektor, penggalan 60 kata": c, "gabungan": g, "gabungan + peringkat ulang": ulang(tanya, g)}
if __name__ == "__main__":
    Q = vektor([s[0] for s in SOAL]); posisi = {}
    for (tanya, pasal, _), q in zip(SOAL, Q):
        for k, s in semua(tanya, q).items():
            posisi.setdefault(k, []).append(1 + int(np.flatnonzero(nomor[np.argsort(-s, kind="stable")] == pasal)[0]))
    print(f"pasal {len(teks)}, kata tengah {np.median([len(t.split()) for t in teks]):.0f}, terpanjang {max(len(t.split()) for t in teks)}, penggalan {len(penggal)}, pertanyaan {len(SOAL)}")
    print("\ncara mencari                 urutan 1  tiga teratas   MRR")
    for k, p in posisi.items():
        p = np.array(p); print(f"{k:<28} {(p == 1).mean():8.3f} {(p <= 3).mean():13.3f} {(1 / p).mean():6.3f}")
    print("\nposisi pasal yang benar                                       kata  vektor  gabungan")
    for i in np.argsort([-abs(np.log(a / b)) for a, b in zip(posisi["kata (BM25)"], posisi["vektor, penggalan 60 kata"])])[:5]:
        print(f"{SOAL[i][0][:59]:<61} {posisi['kata (BM25)'][i]:4d} {posisi['vektor, penggalan 60 kata'][i]:7d} {posisi['gabungan'][i]:9d}")
