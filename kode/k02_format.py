"""Ukuran dan cara baca berkas CSV dibandingkan dengan Parquet."""
import tempfile
from pathlib import Path
import polars as pl
import pyarrow.parquet as pq
from data_udara import berkas, muat

try:
    pl.read_csv(berkas()[0], null_values="NA")
except pl.exceptions.ComputeError as e:
    print("galat tebakan tipe:", str(e).split("\n")[0])

d = muat()
print(f"baris {d.height}, kolom {d.width}")
with tempfile.TemporaryDirectory() as t:
    t = Path(t)
    d.write_csv(t / "a.csv")
    for nama, cara in (("tanpa kompresi", "uncompressed"), ("snappy", "snappy"), ("zstd", "zstd")):
        d.write_parquet(t / f"{cara}.parquet", compression=cara, row_group_size=50_000)
    dasar = (t / "a.csv").stat().st_size
    print("\nberkas                     MB  terhadap CSV")
    print(f"{'CSV':<22} {dasar / 1e6:6.1f} {1:12.2f}")
    for nama in ("uncompressed", "snappy", "zstd"):
        u = (t / f"{nama}.parquet").stat().st_size
        print(f"{'Parquet ' + nama:<22} {u / 1e6:6.1f} {u / dasar:12.2f}")
    m = pq.ParquetFile(t / "zstd.parquet").metadata
    ukuran = {}
    for g in range(m.num_row_groups):
        for k in range(m.num_columns):
            c = m.row_group(g).column(k)
            ukuran[c.path_in_schema] = ukuran.get(c.path_in_schema, 0) + c.total_compressed_size
    print(f"\nkelompok baris {m.num_row_groups}")
    print("byte per kolom (ribu)", {k: round(v / 1e3) for k, v in ukuran.items()})
    dua = ukuran["station"] + ukuran["PM2.5"]
    print(f"kolom station dan PM2.5 saja {dua / 1e3:.0f} ribu byte, {dua / sum(ukuran.values()):.3f} dari isi")
    s = m.row_group(0).column(m.schema.names.index("PM2.5")).statistics
    print(f"catatan kelompok pertama: PM2.5 min {s.min}, maks {s.max}, kosong {s.null_count}")
