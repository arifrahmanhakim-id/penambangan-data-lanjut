"""Mencari kumpulan barang bernilai tinggi dengan pemangkasan TWU."""
import sys
import numpy as np
import polars as pl
from scipy.sparse import csr_matrix
from data_ritel import muat

def bernilai(T, minimum):
    """T: daftar nota berisi kamus barang ke nilainya; mencari kumpulan sampai tiga barang."""
    kode = sorted({b for t in T for b in t})
    no = {b: x for x, b in enumerate(kode)}
    baris, lajur, isi = zip(*((i, no[b], v) for i, t in enumerate(T) for b, v in t.items()))
    U = csr_matrix((isi, (baris, lajur)), (len(T), len(kode)), dtype=float)
    B, total = (U > 0).astype(float), np.asarray(U.sum(1)).ravel()
    simpan = np.flatnonzero(B.T @ total >= minimum)                         # TWU satu barang
    U, B = U[:, simpan].tocsc(), B[:, simpan].tocsc()
    twu = np.triu((B.T @ B.multiply(total[:, None])).toarray(), 1)          # TWU semua pasangan
    nilai = (U.T @ B).toarray()
    hasil = {(kode[simpan[x]],): v for x, v in enumerate(nilai.diagonal()) if v >= minimum}
    P = np.argwhere(twu >= minimum)
    hasil |= {(kode[simpan[x]], kode[simpan[y]]): nilai[x, y] + nilai[y, x] for x, y in P if nilai[x, y] + nilai[y, x] >= minimum}
    diperiksa = [len(simpan), len(P), 0]
    U, B = U.tocsr(), B.tocsr()
    for x in np.unique(P[:, 0]):
        z = np.flatnonzero(twu[x] >= minimum)                               # calon teman barang x
        nota = np.flatnonzero(B[:, [x]].toarray().ravel())
        b, u = B[nota][:, z].toarray(), U[nota][:, z].toarray()
        w = b.T @ (b * total[nota, None])                                   # TWU tiga barang
        v = u.T @ b
        v = v + v.T + b.T @ (b * U[nota][:, [x]].toarray())
        diperiksa[2] += int((np.triu(w, 1) >= minimum).sum())
        hasil |= {(kode[simpan[x]], kode[simpan[z[c]]], kode[simpan[z[e]]]): v[c, e] for c, e in np.argwhere(np.triu(v, 1) >= minimum)}
    return hasil, diperiksa

T = [{"pena": 10, "buku": 30}, {"pena": 10, "laptop": 900}, {"pena": 10, "buku": 30}, {"buku": 60, "laptop": 900}]
print("contoh kecil", {" + ".join(k): int(v) for k, v in bernilai(T, 900)[0].items()})
if __name__ == "__main__":
    d = muat()
    nama = dict(d.group_by("kode").agg(pl.col("nama").mode().min()).iter_rows())
    T = [dict(zip(a, b)) for a, b in d.group_by("nota", maintain_order=True).agg("kode", "nilai").select("kode", "nilai").iter_rows()]
    semua = d["nilai"].sum()
    minimum = float(sys.argv[1] if len(sys.argv) > 1 else 0.003) * semua
    H, diperiksa = bernilai(T, minimum)
    print(f"\nnota {len(T)}, nilai seluruhnya {semua / 1e6:.2f} juta pound, batas {minimum:,.0f} pound")
    print(f"barang {len(nama)}, kumpulan yang lolos TWU: satu {diperiksa[0]}, dua {diperiksa[1]}, tiga {diperiksa[2]}")
    print("ditemukan menurut panjang", {n: sum(len(k) == n for k in H) for n in (1, 2, 3)})
    sering = [k for k, _ in d["kode"].value_counts(sort=True).head(20).iter_rows()]
    untung = [k[0] for k in sorted((k for k in H if len(k) == 1), key=lambda k: -H[k])[:20]]
    print(f"dari 20 barang tersering, {len(set(sering) & set(untung))} juga termasuk 20 barang bernilai tertinggi")
    print("\nkumpulan dua barang atau lebih                                     pound  nota")
    for k in sorted((k for k in H if len(k) > 1), key=lambda k: -H[k])[:6]:
        print(f"{' + '.join(nama[b][:18] for b in k):<62} {H[k]:9,.0f} {sum(all(b in t for b in k) for t in T):5d}")
