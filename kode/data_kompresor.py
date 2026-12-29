"""Meringkas catatan sensor kompresor kereta menjadi fitur per lima menit."""
import io, urllib.request, zipfile
from datetime import datetime
from pathlib import Path
import numpy as np
import polars as pl

DATA = Path(__file__).resolve().parents[1] / "data"
FOLDER = DATA / "unduhan" / "kompresor"
ALAMAT = "https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip"
ANALOG = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current"]
SAKLAR = ["COMP", "DV_eletric", "Towers", "MPG", "LPS"]

def muat():
    """Rata-rata dan simpangan baku setiap sensor untuk setiap lima menit."""
    ringkas = DATA / "kompresor_5menit.parquet"
    if not ringkas.exists():
        zipnya = FOLDER / "k.zip"
        if not zipnya.exists():
            FOLDER.mkdir(parents=True, exist_ok=True)
            zipnya.write_bytes(urllib.request.urlopen(ALAMAT).read())
        z = zipfile.ZipFile(zipnya)
        d = pl.read_csv(io.BytesIO(z.read("MetroPT3(AirCompressor).csv")), infer_schema_length=10000).with_columns(pl.col("timestamp").str.to_datetime())
        print(f"baris mentah {d.height}, {d['timestamp'].min()} sampai {d['timestamp'].max()}")
        d = d.sort("timestamp").group_by_dynamic("timestamp", every="5m").agg(
            *[pl.col(k).mean().alias(k) for k in ANALOG + SAKLAR], *[pl.col(k).std().alias(k + "_sb") for k in ANALOG], pl.len().alias("n"))
        d = d.filter(pl.col("n") >= 10).drop("n").drop_nulls().rename({"timestamp": "waktu"})
        d.write_parquet(ringkas, compression="zstd")
    return pl.read_parquet(ringkas)

GANGGUAN = [(datetime(2020, 4, 18, 0, 0), datetime(2020, 4, 18, 23, 59)), (datetime(2020, 5, 29, 23, 30), datetime(2020, 5, 30, 6, 0)),
            (datetime(2020, 6, 5, 10, 0), datetime(2020, 6, 7, 14, 30)), (datetime(2020, 7, 15, 14, 30), datetime(2020, 7, 15, 19, 0))]

def bagi():
    """Latih Februari sampai pertengahan Maret, ambang dari akhir Maret, uji sejak April."""
    d = muat()
    w = d["waktu"].to_numpy()
    X = d.drop("waktu").to_numpy()
    t = [np.datetime64(s) for s in ("2020-03-16", "2020-04-01")]
    label = np.zeros(len(d), int)
    for i, (a, b) in enumerate(GANGGUAN, 1):
        label[(w >= np.datetime64(a)) & (w <= np.datetime64(b))] = i
    return w, X, label, w < t[0], (w >= t[0]) & (w < t[1]), w >= t[1], d.columns[1:]
