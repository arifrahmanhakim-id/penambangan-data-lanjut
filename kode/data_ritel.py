"""Menyiapkan transaksi toko daring 2009-2011 menjadi satu tabel yang bersih."""
import io, urllib.request, zipfile
from pathlib import Path
import polars as pl

DATA = Path(__file__).resolve().parents[1] / "data"
FOLDER = DATA / "unduhan" / "ritel"
ALAMAT = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"

def muat():
    """Satu baris per barang per nota, tanpa pembatalan dan tanpa pembeli anonim."""
    bersih = DATA / "ritel_bersih.parquet"
    if bersih.exists():
        return pl.read_parquet(bersih)
    zipnya = FOLDER / "ritel.zip"
    if not zipnya.exists():
        FOLDER.mkdir(parents=True, exist_ok=True)
        zipnya.write_bytes(urllib.request.urlopen(ALAMAT).read())
    import pandas as pd
    isi = io.BytesIO(zipfile.ZipFile(zipnya).read("online_retail_II.xlsx"))
    d = pd.concat(pd.read_excel(isi, sheet_name=None, engine="calamine", dtype={"Invoice": str, "StockCode": str, "Description": str}))
    d = pl.from_pandas(d.rename(columns={"Customer ID": "pembeli", "InvoiceDate": "waktu", "Invoice": "nota", "StockCode": "kode",
                                         "Description": "nama", "Quantity": "banyak", "Price": "harga"})[["nota", "pembeli", "waktu", "kode", "nama", "banyak", "harga"]])
    awal = d.height
    d = d.unique(maintain_order=True)              # kedua lembar memuat sebagian transaksi yang sama
    kembar = awal - d.height
    d = d.filter(pl.col("pembeli").is_not_null() & ~pl.col("nota").str.starts_with("C") & (pl.col("banyak") > 0) & (pl.col("harga") > 0)
                 & pl.col("kode").str.contains(r"^\d{5}"))
    d = d.group_by("nota", "pembeli", "kode", maintain_order=True).agg(pl.col("waktu").min(), pl.col("nama").first().str.strip_chars(),
        pl.col("banyak").sum(), (pl.col("banyak") * pl.col("harga")).sum().round(2).alias("nilai")).with_columns(pl.col("pembeli").cast(pl.Int64)).sort("waktu", "nota")
    print(f"baris mentah {awal}, kembar {kembar}, setelah dibersihkan {d.height}")
    d.write_parquet(bersih, compression="zstd")
    return d

if __name__ == "__main__":
    d = muat()
    print(f"nota {d['nota'].n_unique()}, pembeli {d['pembeli'].n_unique()}, barang {d['kode'].n_unique()}, {d['waktu'].min():%d-%m-%Y} sampai {d['waktu'].max():%d-%m-%Y}")
