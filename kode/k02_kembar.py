"""Mencocokkan nama barang yang ditulis berbeda, dengan penyaringan calon dan jarak sunting"""
import io, time, zipfile
from collections import defaultdict
import numpy as np
import pandas as pd
from data_ritel import FOLDER, DATA, muat

def jarak(a, b):
    """Jarak Levenshtein dengan dua baris tabel."""
    lama = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        baru = [i]
        for j, y in enumerate(b, 1):
            baru.append(min(lama[j] + 1, baru[-1] + 1, lama[j - 1] + (x != y)))
        lama = baru
    return lama[-1]

def huruf3(s):
    s = f"  {s} "
    return {s[i:i + 3] for i in range(len(s) - 2)}

def jaccard(a, b):
    return len(a & b) / len(a | b)

print("jarak WHITE HEART ke WHTE HEARTS", jarak("WHITE HEART", "WHTE HEARTS"))
muat()                                                   # mengunduh bila berkasnya belum ada
simpan = FOLDER / "nama.parquet"
if not simpan.exists():
    isi = io.BytesIO(zipfile.ZipFile(FOLDER / "ritel.zip").read("online_retail_II.xlsx"))
    d = pd.concat(pd.read_excel(isi, sheet_name=None, engine="calamine", usecols=["StockCode", "Description"], dtype=str))
    d.dropna().groupby(["StockCode", "Description"]).size().rename("n").reset_index().to_parquet(simpan)
d = pd.read_parquet(simpan)
d = d[d.StockCode.str.fullmatch(r"\d{5}") & (d.n >= 5)]
d["nama"] = d.Description.str.upper().str.replace(r"[^A-Z0-9 ]", " ", regex=True).str.split().str.join(" ")
d = d[d.nama.str.len() >= 8].drop_duplicates(["StockCode", "nama"]).reset_index(drop=True)
kode, nama = d.StockCode.to_numpy(), d.nama.to_numpy(); n = len(d)
per_kode = defaultdict(list)
for i, k in enumerate(kode): per_kode[k].append(i)
benar = {(i, j) for v in per_kode.values() for x, i in enumerate(v) for j in v[x + 1:]}
print(f"nama berbeda {n}, kode {len(per_kode)}, pasangan mungkin {n * (n - 1) // 2:,}, pasangan sekode {len(benar)}")

# penyaringan calon: hanya pasangan yang berbagi potongan huruf yang jarang
T = [huruf3(s) for s in nama]; letak = defaultdict(list)
for i, t in enumerate(T):
    for g in t: letak[g].append(i)
print("\nbatas kekerapan potongan   calon    pasangan sekode yang tersisa")
for batas in (10, 30, 100):
    calon = {(i, j) for v in letak.values() if len(v) <= batas
             for x, i in enumerate(v) for j in v[x + 1:]}
    print(f"{batas:24d} {len(calon):8,d} {len(calon & benar) / len(benar):28.3f}")
calon = sorted(calon)

mulai = time.time()
sj = np.array([jaccard(T[i], T[j]) for i, j in calon]); yb = np.array([p in benar for p in calon])
def kata(i, j):
    a, b = sorted(nama[i].split()), sorted(nama[j].split())
    return " ".join(a), " ".join(b)
kuat = np.flatnonzero(sj >= 0.3)
sl = np.zeros(len(calon)); su = np.zeros(len(calon))
for q in kuat:
    i, j = calon[q]; a, b = nama[i], nama[j]
    sl[q] = 1 - jarak(a, b) / max(len(a), len(b))
    a, b = kata(i, j); su[q] = 1 - jarak(a, b) / max(len(a), len(b))
print(f"\nmembandingkan {len(calon):,} calon")
print("ukuran                  ambang   presisi   recall     F1")
for judul, s in (("potongan tiga huruf", sj), ("jarak sunting", sl), ("sunting, kata diurutkan", su)):
    hasil = []
    for t in np.arange(0.4, 0.99, 0.02):
        p = s >= t; tp = (p & yb).sum(); hasil.append((2 * tp / (p.sum() + len(benar)), t, tp / max(p.sum(), 1), tp / len(benar)))
    f, t, p, r = max(hasil); print(f"{judul:24s} {t:5.2f} {p:9.3f} {r:8.3f} {f:6.3f}")
print("\npasangan paling mirip yang kodenya berbeda")
salah = [q for q in np.argsort(-su, kind="stable") if not yb[q] and nama[calon[q][0]] != nama[calon[q][1]]][:4]
for q in salah: i, j = calon[q]; print(f"{su[q]:.2f}  {nama[i][:36]:36s} | {nama[j][:36]}")
print("pasangan sekode yang paling berbeda")
beda = sorted(benar, key=lambda p: (jaccard(T[p[0]], T[p[1]]), p))[:4]
for i, j in beda: print(f"{jaccard(T[i], T[j]):.2f}  {nama[i][:36]:36s} | {nama[j][:36]}")
sama = pd.Series(kode).groupby(nama).nunique(); print("nama yang sama persis dipakai lebih dari satu kode", int((sama > 1).sum()))
