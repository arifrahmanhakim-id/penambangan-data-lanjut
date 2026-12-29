"""PrefixSpan sederhana, lalu pembanding dengan urutan nota yang diacak."""
import sys
from collections import Counter, defaultdict
import numpy as np
import polars as pl
from data_ritel import muat

def prefixspan(D, minimum, panjang=3):
    """Pola barang berurutan; D berisi daftar keranjang per pembeli."""
    hasil = {}
    def tumbuh(awalan, proyeksi):
        """proyeksi: nomor pembeli dan keranjang pertama yang boleh dipakai."""
        letak = defaultdict(dict)
        for i, mulai in proyeksi:
            for t in range(mulai, len(D[i])):
                for b in D[i][t]:
                    letak[b].setdefault(i, t + 1)
        for b, p in letak.items():
            if len(p) >= minimum:
                hasil[awalan + (b,)] = len(p)
                if len(awalan) + 1 < panjang:
                    tumbuh(awalan + (b,), list(p.items()))
    tumbuh((), [(i, 0) for i in range(len(D))])
    return hasil

kecil = [[{"roti"}, {"susu"}, {"teh"}], [{"roti", "teh"}, {"susu"}], [{"susu"}, {"roti"}], [{"roti"}, {"teh"}, {"susu"}]]
print("contoh kecil", {" > ".join(k): v for k, v in sorted(prefixspan(kecil, 3).items(), key=lambda t: (len(t[0]), t[0]))})

if __name__ == "__main__":
    BAGIAN = float(sys.argv[1]) if len(sys.argv) > 1 else 0.06
    d = muat()
    nama = dict(d.group_by("kode").agg(pl.col("nama").mode().min()).iter_rows())
    n = d.group_by("pembeli", "nota").agg(pl.col("waktu").min(), pl.col("kode")).sort("pembeli", "waktu", "nota")
    D = [[set(k) for k in b] for b in n.group_by("pembeli", maintain_order=True).agg("kode")["kode"]]
    D = [b for b in D if len(b) >= 2]
    batas = int(np.ceil(BAGIAN * len(D)))
    ada = Counter(k for b in D for k in set().union(*b))
    D = [[{k for k in t if ada[k] >= batas} for t in b] for b in D]
    H = prefixspan(D, batas)
    print(f"\npembeli dengan dua nota atau lebih {len(D)}, dukungan minimum {batas}")
    print("banyak pola menurut panjang", dict(sorted(Counter(map(len, H)).items())))
    dua = {k: v for k, v in H.items() if len(k) == 2}
    print(f"pola dua langkah {len(dua)}, di antaranya barang yang sama dibeli lagi {sum(a == b for a, b in dua)}")
    a = np.random.default_rng(7)
    barang = {b: x for x, b in enumerate(sorted({b for p in dua for b in p}))}
    beda = [p for p in dua if p[0] != p[1]]
    kiri, kanan = (np.array([barang[p[x]] for p in beda]) for x in (0, 1))
    def hitung(acak):
        """Pembeli yang membeli barang kiri, lalu barang kanan pada nota sesudahnya."""
        awal = np.full((len(D), len(barang)), 9999, np.int16); akhir = np.full_like(awal, -1)
        for i, b in enumerate(D):
            urut = a.permutation(len(b)) if acak else range(len(b))
            for t, x in enumerate(urut):
                k = [barang[g] for g in b[x] if g in barang]
                akhir[i, k] = t; awal[i, k] = np.minimum(awal[i, k], t)
        return (awal[:, kiri] < akhir[:, kanan]).sum(0)
    assert (hitung(False) == [dua[p] for p in beda]).all()
    A = np.array([hitung(True) for _ in range(20)])
    lebih = {p: (dua[p] - m) / s for p, m, s in zip(beda, A.mean(0), A.std(0))}
    print(f"pola dua barang berbeda {len(beda)}, melebihi urutan acak dengan z > 3: {sum(z > 3 for z in lebih.values())}, z > 5: {sum(z > 5 for z in lebih.values())}")
    print("\nterbanyak menurut dukungan                                            n   acak     z")
    def cetak(p):
        print(f"{nama[p[0]][:31]:<31} > {nama[p[1]][:31]:<31} {dua[p]:5d} {A.mean(0)[beda.index(p)]:6.0f} {lebih[p]:5.1f}")
    for p in sorted(beda, key=dua.get, reverse=True)[:3]: cetak(p)
    print("terkuat menurut urutan")
    for p in sorted(beda, key=lebih.get, reverse=True)[:5]: cetak(p)
