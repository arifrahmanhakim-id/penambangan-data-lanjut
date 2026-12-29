"""Kontrak data dengan Pandera, diuji dengan kerusakan yang disengaja."""
import pandera.polars as pa
import polars as pl
from data_udara import muat

kontrak = pa.DataFrameSchema({
    "station": pa.Column(str, pa.Check.str_matches(r"^[A-Z][a-z]+$")),
    "waktu": pa.Column(pl.Datetime("us")),
    "PM2.5": pa.Column(float, pa.Check.in_range(0, 1000), nullable=True),
    "PM10": pa.Column(float, pa.Check.in_range(0, 1000), nullable=True),
    "TEMP": pa.Column(float, pa.Check.in_range(-30, 50), nullable=True),
    "PRES": pa.Column(float, pa.Check.in_range(950, 1060), nullable=True),
}, unique=["station", "waktu"])

def periksa(nama, d):
    try:
        kontrak.validate(d, lazy=True)
        print(f"{nama:<32} lolos")
    except pa.errors.SchemaErrors as e:
        kolom = set(e.failure_cases["column"].to_list())
        print(f"{nama:<32} ditolak pada", ", ".join(sorted(k or "station+waktu" for k in kolom)))

d = muat().filter(pl.col("station") == "Dongsi").select(kontrak.columns.keys())
periksa("data asli", d)
rusak = {
    "suhu dalam Fahrenheit": d.with_columns(pl.col("TEMP") * 9 / 5 + 32),
    "kode -999 untuk nilai kosong": d.with_columns(pl.col("PM2.5").fill_null(-999.0)),
    "satu hari terkirim dua kali": pl.concat([d, d.head(24)]),
    "PM10 terbaca sebagai teks": d.with_columns(pl.col("PM10").cast(pl.String)),
    "suhu tertukar dengan tekanan": d.rename({"TEMP": "x", "PRES": "TEMP"}).rename({"x": "PRES"}),
    "PM2.5 bergeser naik 30%": d.with_columns((pl.col("PM2.5") * 1.3).clip(0, 999)),
}
for nama, x in rusak.items():
    periksa(nama, x)

awal, naik = d["PM2.5"].drop_nulls(), rusak["PM2.5 bergeser naik 30%"]["PM2.5"].drop_nulls()
print(f"\nmedian PM2.5 semula {awal.median():.0f}, sesudah bergeser {naik.median():.0f}")
