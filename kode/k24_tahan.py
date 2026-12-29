"""Bagian mana yang berjasa, apa yang terjadi bila sensor mati, dan bagaimana kinerja diawasi setiap bulan."""
import numpy as np
import polars as pl
from k24_sistem import AMBANG, latih, ramal, tabel

t = tabel(); mulai = pl.date(2016, 3, 1); A, U = t.filter(pl.col("untuk") < mulai), t.filter((pl.col("untuk") >= mulai) & (pl.col("n_jawab") >= 8))
y = (U["jawab"] > AMBANG).to_numpy()
def rugi(k, y=y): return 100 * ((k & ~y).mean() + 4 * (~k & y).mean())
KELOMPOK = {"kadar 3 sampai 24 jam terakhir": ["akhir", "PM2.5_3", "PM2.5_6", "PM2.5_24", "ragam"], "kadar siang hari ini dan sepekan": ["siang_ini", "siang_7"],
            "gas lain (CO dan NO2)": ["CO", "NO2"], "cuaca malam": ["TEMP", "PRES", "DEWP", "WSPM", "naik_tekanan"], "rata-rata kota": ["kota_3"], "bulan": ["bulan"]}
m = latih(A); r = ramal(m, U); p = r["peluang"].to_numpy(); dasar = rugi(p > .2)
print(f"semua bagian: kerugian {dasar:.1f} per 100 hari\n\nkelompok fitur yang dibuang           kerugian   perubahan")
for n, k in KELOMPOK.items(): q = ramal(latih(A.drop(k)), U)["peluang"].to_numpy(); print(f"{n:<37} {rugi(q > .2):8.1f} {rugi(q > .2) - dasar:+11.1f}")
mentah = m["kelas"].predict_proba(U[m["kolom"]].to_numpy())[:, 1]
print("\nlangkah keputusan yang diganti        kerugian   perubahan")
for n, k in (("peluang tanpa kalibrasi", mentah > .2), ("ambang 0,5", p > .5), ("ramalan tengah terhadap 75", (r["tengah"] > AMBANG).to_numpy())): print(f"{n:<37} {rugi(k):8.1f} {rugi(k) - dasar:+11.1f}")

a = np.random.default_rng(7); isi = [k for k in m["kolom"] if k not in ("kota_3", "bulan")]
print("\nkerugian pada baris yang sensornya dimatikan\nbagian mati   sebelum dimatikan   dibiarkan kosong   diisi rata-rata stasiun lain")
for b in (.1, .3, .6):
    mati = a.random(len(U)) < b; X = U.with_columns(pl.Series("mati", mati)); K = X.with_columns([pl.when("mati").then(None).otherwise(pl.col(k)).alias(k) for k in isi])
    K = K.with_columns(pl.col("PM2.5_3").mean().over("untuk").alias("kota_3"))      # hanya dari stasiun yang hidup
    G = K.with_columns([pl.col(k).fill_null(pl.col(k).mean().over("untuk")).alias(k) for k in isi])
    h = [ramal(m, z.drop("mati"))["peluang"].to_numpy() > .2 for z in (K, G)]
    print(f"{b:<13.0%} {rugi((p > .2)[mati], y[mati]):17.1f} {rugi(h[0][mati], y[mati]):18.1f} {rugi(h[1][mati], y[mati]):30.1f}")

b = (r["untuk"].dt.year() * 12 + r["untuk"].dt.month()).to_numpy(); j, lo, hi = (r[k].to_numpy() for k in ("jawab", "bawah", "atas"))
print("\nbulan      " + "".join(f"{(k - 1) % 12 + 1:6d}" for k in np.unique(b)))
for n, f in (("kerugian", lambda i: f"{rugi(p[i] > .2, y[i]):6.0f}"), ("cakupan", lambda i: f"{((j[i] >= lo[i]) & (j[i] <= hi[i])).mean():6.2f}"), ("peluang", lambda i: f"{p[i].mean():6.2f}"), ("kenyataan", lambda i: f"{y[i].mean():6.2f}")):
    print(f"{n:<11}" + "".join(f(b == k) for k in np.unique(b)))
