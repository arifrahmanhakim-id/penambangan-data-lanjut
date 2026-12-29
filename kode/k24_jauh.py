"""Seberapa jauh ramalan masih berguna, dan apakah aplikasi dapat dipakai di stasiun baru"""
from datetime import date, timedelta
import numpy as np
import polars as pl
from k24_sistem import AMBANG, BIAYA_LUPUT, latih, ramal, tabel

t = tabel(); mulai = date(2016, 3, 1); biaya = lambda k, y: 100 * ((k & ~y).mean() + BIAYA_LUPUT * (~k & y).mean())
def geser(t, h):
    """Jawaban digeser sehingga keadaan malam ini dipakai untuk h hari ke depan."""
    asal = (pl.col("hari") - pl.duration(days=h - 1)).alias("hari")
    j = t.select("station", asal, "jawab", "n_jawab")
    t = t.drop("jawab", "n_jawab").join(j, on=["station", "hari"], how="inner")
    t = t.with_columns(untuk=pl.col("hari") + pl.duration(days=h))
    t = t.with_columns(bulan=pl.col("untuk").dt.month())
    return t.sort("untuk", "station")
def ringkas(r): u = r.filter(pl.col("n_jawab") >= 8); y = (u["jawab"] > AMBANG).to_numpy(); return u, y, u["peringatan"].to_numpy()
print("hari ke depan   tertangkap   presisi   biaya         nilai terakhir         selalu           cakupan          lebar"); simpan = {}
for h in (1, 2, 3, 5):
    g = geser(t, h); r = ramal(latih(g.filter(pl.col("untuk") < mulai)), g.filter(pl.col("untuk") >= mulai)); u, y, k = ringkas(r); simpan[h] = r; akhir = (u["akhir"] > AMBANG).fill_null(False).to_numpy(); j, b, a = (u[c].to_numpy() for c in ("jawab", "bawah", "atas"))
    print(f"{h:13d} {k[y].mean():12.3f} {y[k].mean():9.3f} {biaya(k, y):7.1f} {biaya(akhir, y):22.1f} {biaya(y | True, y):14.1f} {((j >= b) & (j <= a)).mean():17.3f} {np.median(a - b):14.0f}")
A = simpan[1].select("station", "untuk", "jawab", "n_jawab", satu="peringatan"); J = A.join(simpan[3].select("station", "untuk", tiga="peringatan"), on=["station", "untuk"]).filter(pl.col("n_jawab") >= 8); s, d3, y = J["satu"].to_numpy(), J["tiga"].to_numpy(), (J["jawab"] > AMBANG).to_numpy()
print(f"\nperingatan tiga hari sebelumnya berubah pada malam terakhir: {(s != d3).mean():.3f}; dicabut {(d3 & ~s).mean():.3f}, baru muncul {(~d3 & s).mean():.3f}")
print("bila keduanya memperingatkan, benar-benar buruk {:.3f}; bila malam terakhir mencabutnya {:.3f}".format(y[s & d3].mean(), y[~s & d3].mean()))
print("\nbiaya per 100 hari di stasiun baru tanpa riwayat latih\nstasiun            hari buruk          ikut dilatih          stasiun baru           60 hari pertama"); m0 = latih(t.filter(pl.col("untuk") < mulai)); H = []
for n in ("Dongsi", "Huairou", "Dingling", "Wanshouxigong", "Shunyi", "Aotizhongxin"):
    uji = t.filter((pl.col("untuk") >= mulai) & (pl.col("station") == n)); m1 = latih(t.filter((pl.col("untuk") < mulai) & (pl.col("station") != n))); _, y, k0 = ringkas(ramal(m0, uji)); _, y1, k1 = ringkas(ramal(m1, uji)); H.append((biaya(k0, y), biaya(k1, y))); print(f"{n:18s} {y.mean():10.3f} {H[-1][0]:21.1f} {H[-1][1]:21.1f} {biaya(k1[:60], y[:60]):24.1f}")
print(f"{'rata-rata':18s} {np.mean([h[0] for h in H]):32.1f} {np.mean([h[1] for h in H]):21.1f}")
