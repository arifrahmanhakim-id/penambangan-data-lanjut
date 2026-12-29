"""Rapor mutu data menurut kelengkapan, keunikan, kesahihan, dan konsistensi."""
import math
import polars as pl
from data_udara import UKUR, muat

d = muat()
n = d.height
print("kelengkapan", {k: round(1 - d[k].null_count() / n, 4) for k in UKUR})
print(f"baris lengkap di semua pengukuran {d.drop_nulls(UKUR).height / n:.4f}")
bebas = math.prod(1 - d[k].null_count() / n for k in UKUR)
print(f"perkiraan bila kekosongan saling bebas {bebas:.4f}")
print(f"pasangan stasiun dan waktu yang unik {d.select(pl.struct('station', 'waktu').n_unique()).item() / n:.4f}")
jam = d.group_by("station").agg(pl.len(), awal=pl.col("waktu").min(), akhir=pl.col("waktu").max())
harus = (jam["akhir"][0] - jam["awal"][0]).total_seconds() / 3600 + 1
print(f"jam per stasiun {jam['len'].min()} sampai {jam['len'].max()}, seharusnya {harus:.0f}")

c = d.with_columns(run=pl.col("PM10").rle_id().over("station"))
c = c.with_columns(macet=(pl.len().over("station", "run") >= 12) & pl.col("PM10").is_not_null())
aturan = {
    "PM2.5 melebihi PM10": pl.col("PM2.5") > pl.col("PM10"),
    "PM2.5 melebihi PM10 lebih dari 10%": pl.col("PM2.5") > 1.1 * pl.col("PM10"),
    "titik embun di atas suhu": pl.col("DEWP") > pl.col("TEMP"),
    "PM10 tepat di batas alat 999": pl.col("PM10") >= 999,
    "O3 di atas 500": pl.col("O3") > 500,
    "PM10 sama 12 jam atau lebih": pl.col("macet"),
}
print("\npemeriksaan                          baris   bagian")
for nama, a in aturan.items():
    k = c.select(a.fill_null(False).sum()).item()
    print(f"{nama:<35} {k:6d} {k / n:8.5f}")

s = (d.group_by("station").agg(k=(1 - pl.col("PM2.5").is_null().mean()), c=(1 - pl.col("CO").is_null().mean()))
     .sort("c"))
print("\nstasiun paling tidak lengkap untuk CO", s.head(2).rows())
g = (d.with_columns(h=pl.col("PM2.5").is_null()).with_columns(r=pl.col("h").rle_id().over("station"))
     .filter("h").group_by("station", "r").len()["len"])
print(f"celah PM2.5: {len(g)}, sepanjang satu jam {(g == 1).mean():.3f}, terpanjang {g.max()} jam")
print(f"jam kosong yang berada dalam celah 24 jam atau lebih {g.filter(g >= 24).sum() / g.sum():.3f}")
