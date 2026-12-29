"""Memuat data kualitas udara per jam dari 12 stasiun di Beijing, 2013 sampai 2017."""
import io, urllib.request, zipfile
from pathlib import Path
import polars as pl

DATA = Path(__file__).resolve().parents[1] / "data"
FOLDER = DATA / "unduhan" / "udara"
ALAMAT = ("https://archive.ics.uci.edu/static/public/501/"
          "beijing+multi+site+air+quality+data.zip")
UKUR = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]

def berkas():
    if not list(FOLDER.glob("**/PRSA_Data_*.csv")):
        luar = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(ALAMAT).read()))
        for nama in luar.namelist():
            if nama.endswith(".zip"):
                zipfile.ZipFile(io.BytesIO(luar.read(nama))).extractall(FOLDER)
    return sorted(FOLDER.glob("**/PRSA_Data_*.csv"))

def muat():
    """Satu tabel dengan kolom waktu, tipe angka yang seragam, urut per stasiun."""
    tipe = {k: pl.Float64 for k in UKUR}
    d = pl.concat([pl.read_csv(b, null_values="NA", schema_overrides=tipe) for b in berkas()])
    return (d.with_columns(waktu=pl.datetime("year", "month", "day", "hour"))
            .select("station", "waktu", *UKUR, "wd").sort("station", "waktu"))
