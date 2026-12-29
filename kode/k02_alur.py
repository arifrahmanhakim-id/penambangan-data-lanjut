"""Alur dari data mentah ke data siap pakai yang dapat diulang."""
import hashlib
import polars as pl
from data_udara import DATA, UKUR, muat

def bersihkan(d):
    """Setiap langkah mencatat banyaknya nilai yang diubah."""
    catatan = {}
    aneh = (pl.col("PM2.5") > 1.1 * pl.col("PM10")).fill_null(False)
    catatan["PM2.5 dan PM10 dikosongkan, tidak konsisten"] = d.select(aneh.sum()).item()
    d = d.with_columns(pl.when(aneh).then(None).otherwise(pl.col(k)).alias(k) for k in ("PM2.5", "PM10"))
    run = pl.col("PM10").rle_id().over("station")
    d = d.with_columns(r=run).with_columns(m=(pl.len().over("station", "r") >= 12) & pl.col("PM10").is_not_null())
    catatan["PM10 dikosongkan, alat macet"] = d["m"].sum()
    d = d.with_columns(pl.when("m").then(None).otherwise("PM10").alias("PM10")).drop("r", "m")
    kosong = d.select(pl.col(UKUR).is_null().sum()).sum_horizontal().item()
    # penanda disimpan sebelum celah diisi, paling lama 3 jam, dari masa lalu
    d = d.with_columns(pl.col("PM2.5").is_null().alias("pm25_kosong"))
    d = d.with_columns(pl.col(UKUR).fill_null(strategy="forward", limit=3).over("station"))
    sisa = d.select(pl.col(UKUR).is_null().sum()).sum_horizontal().item()
    catatan["nilai kosong yang diisi"] = kosong - sisa
    catatan["nilai kosong yang dibiarkan"] = sisa
    return d, catatan

mentah = muat()
bersih, catatan = bersihkan(mentah)
assert bersih.height == mentah.height and bersih.select(pl.struct("station", "waktu").is_unique().all()).item()
for k, v in catatan.items():
    print(f"{k:<46} {v:7d}")
tujuan = DATA / "udara_bersih.parquet"
sidik = lambda x: hashlib.sha256(x.write_csv().encode()).hexdigest()[:12]
bersih.write_parquet(tujuan)
print(f"baris {bersih.height}, kolom {bersih.width}, ukuran {tujuan.stat().st_size / 1e6:.1f} MB")
print("dijalankan ulang menghasilkan isi yang sama:", sidik(bersih) == sidik(bersihkan(muat())[0]))
