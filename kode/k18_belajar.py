"""Saran untuk keranjang yang sedang diisi, belajar sambil menampilkan, dan menilai aturan baru dari catatan lama."""
import numpy as np
import polars as pl
from scipy.sparse import csr_matrix
from data_ritel import muat

d = muat().select("nota", "kode", "waktu").unique(["nota", "kode"]); t = pl.datetime(2011, 9, 9)
lama, baru = d.filter(pl.col("waktu") < t), d.filter(pl.col("waktu") >= t)
kode = sorted(lama["kode"].value_counts().filter(pl.col("count") >= 20)["kode"]); no = {k: i for i, k in enumerate(kode)}
x = lama.filter(pl.col("kode").is_in(kode)); f = x["nota"].to_pandas().factorize()[0]
B = csr_matrix((np.ones(len(f)), (f, [no[k] for k in x["kode"]])), (f.max() + 1, len(kode)))
C = (B.T @ B).toarray(); n = C.diagonal().copy(); np.fill_diagonal(C, 0); a = np.random.default_rng(7)
isi = [np.array([no[k] for k in g]) for g in baru.filter(pl.col("kode").is_in(kode)).sort("nota", "kode").group_by("nota", maintain_order=True).agg("kode")["kode"]]
isi = [k for k in isi if 3 <= len(k) <= 60]; isi = [isi[i] for i in a.choice(len(isi), 2000, False)]
dekat = C / np.sqrt(np.outer(n + 10, n + 10)); lanjut = C / n[:, None]
def kena(skor):
    """Satu barang disembunyikan; apakah muncul di antara sepuluh saran?"""
    h = []
    for k, s in zip(isi, sembunyi):
        r = np.setdiff1d(k, s); v = skor(r).copy(); v[r] = -1; h.append((v > v[s]).sum() < 10)
    return np.mean(h)
sembunyi = [a.choice(k) for k in isi]
print("saran untuk 2.000 keranjang        barang tersembunyi masuk sepuluh teratas")
for nama, s in (("terlaris", lambda r: n), ("satu barang terakhir", lambda r: dekat[r[-1]]), ("seluruh isi keranjang", lambda r: dekat[r].sum(0)), ("seluruh isi, peluang lanjutan", lambda r: lanjut[r].sum(0))):
    print(f"{nama:<34} {kena(s):20.3f}")

LAJU = np.array([.02, .025, .03, .03, .035, .04, .04, .045, .05, .06]); U, N = 300, 20000
def main(cara, benih=7):
    """Tiga ratus ulangan berjalan bersama; hasilnya klik dan bagian tampilan barang terbaik."""
    a = np.random.default_rng(benih); s, g = np.zeros((U, 10)), np.zeros((U, 10)); b = np.arange(U)
    for t in range(N):
        if cara == "diundi rata": i = a.integers(0, 10, U)
        elif cara == "Thompson": i = a.beta(s + 1, g + 1).argmax(1)
        elif cara == "batas atas (UCB)": m = s + g; i = np.where(m.min(1) == 0, m.argmin(1), (s / np.maximum(m, 1) + np.sqrt(2 * .04 * np.log(t + 1) / np.maximum(m, 1))).argmax(1))
        else:
            i = ((s + 1) / (s + g + 25)).argmax(1); e = {"selalu yang terbaik sejauh ini": 0, "10% diundi": .1}[cara]
            i = np.where(a.random(U) < e, a.integers(0, 10, U), i)
        k = a.random(U) < LAJU[i]; s[b, i] += k; g[b, i] += ~k
    return s.sum(1), (s + g)[:, -1] / N
print(f"\n{N} tampilan, sepuluh barang, peluang klik 0,02 sampai 0,06\ncara memilih                       klik   persentil 10   tampilan barang terbaik")
for c in ("diundi rata", "selalu yang terbaik sejauh ini", "10% diundi", "batas atas (UCB)", "Thompson"):
    k, p = main(c); print(f"{c:<32} {k.mean():6.0f} {np.quantile(k, .1):14.0f} {p.mean():25.2f}")

jenis = lambda m, a: a.integers(0, 2, m)                       # dua golongan pengunjung
KLIK = np.array([[.10, .04, .02], [.02, .04, .08]]); LAMA = np.array([[.1, .2, .7], [.7, .2, .1]]); BARU = np.array([[.8, .1, .1], [.1, .1, .8]])
asli = (KLIK * BARU).sum(1).mean(); H = []
for r in range(1000):
    a = np.random.default_rng(r); g = jenis(5000, a); i = (a.random(5000)[:, None] > LAMA[g].cumsum(1)).sum(1); k = a.random(5000) < KLIK[g, i]; w = BARU[g, i] / LAMA[g, i]
    polos = sum((BARU.mean(0)[j]) * k[i == j].mean() for j in range(3)); H.append([k.mean(), polos, (w * k).mean(), (w * k).sum() / w.sum()])
H = np.array(H); print(f"\nlaju klik aturan baru yang sebenarnya {asli:.4f}\ntaksiran dari 5.000 catatan aturan lama   rata-rata   simpangan")
for n_, h in zip(("laju klik aturan lama", "rata-rata per barang", "dibobot kebalikan peluang", "dibobot dan diseragamkan"), H.T): print(f"{n_:<41} {h.mean():9.4f} {h.std():11.4f}")
