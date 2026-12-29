"""Kueri pada sepuluh juta baris dengan Polars dan DuckDB."""
import tempfile, time
from pathlib import Path
import duckdb
import polars as pl
from data_udara import muat

d = muat()
with tempfile.TemporaryDirectory() as t:
    csv, pq = Path(t, "besar.csv"), Path(t, "besar.parquet")
    besar = pl.concat([d.with_columns(salinan=pl.lit(i)) for i in range(24)])
    besar.write_csv(csv), besar.write_parquet(pq)
    print(f"baris {besar.height}")
    del besar

    def rapor(sumber):
        return (sumber.filter(pl.col("waktu") >= pl.datetime(2016, 1, 1))
                .group_by("station").agg(pl.col("PM2.5").mean().round(1).alias("rata"))
                .sort("rata", descending=True))

    rencana = rapor(pl.scan_parquet(pq)).explain()
    print("\n".join(b.strip()[:86] for b in rencana.split("\n")
                    if "PROJECT" in b or "SELECTION" in b))
    sql = f"""SELECT station, round(avg("PM2.5"), 1) AS rata FROM '{pq.as_posix()}'
              WHERE waktu >= '2016-01-01' GROUP BY station ORDER BY rata DESC"""
    kueri = {
        "Polars, CSV dibaca utuh": lambda: rapor(pl.read_csv(csv, try_parse_dates=True).lazy()).collect(),
        "Polars, Parquet malas": lambda: rapor(pl.scan_parquet(pq)).collect(),
        "DuckDB, Parquet": lambda: duckdb.sql(sql).pl(),
    }
    dasar, isi = None, []
    print("\ncara                       detik  kali lebih cepat")
    for nama, f in kueri.items():
        lama = []
        for _ in range(3):
            a = time.perf_counter(); h = f(); lama.append(time.perf_counter() - a)
        m = sorted(lama)[1]; dasar = dasar or m; isi.append(dict(h.iter_rows()))
        print(f"{nama:<25} {m:6.2f} {dasar / m:8.0f}")
    print("hasil ketiga cara sama:", isi[0] == isi[1] == isi[2])
    print("tertinggi", list(isi[2].items())[:2], "terendah", list(isi[2].items())[-1])
