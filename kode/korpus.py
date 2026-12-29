"""Menyiapkan kalimat dari sebagian Wikipedia bahasa Indonesia (CC BY-SA 4.0) dan fungsi pengolah kata."""
import re, urllib.request
from collections import Counter
from pathlib import Path
import polars as pl

FOLDER = Path(__file__).resolve().parents[1] / "data" / "unduhan" / "wiki"
ALAMAT = "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.id/train-00000-of-00003.parquet"
KATA = re.compile(r"[a-z]+(?:-[a-z]+)*")

def pecah(teks):
    """Huruf kecil, lalu deretan huruf; kata ulang seperti anak-anak tetap utuh."""
    return KATA.findall(teks.lower())

def artikel(n=60000, minimum=1500):
    berkas = FOLDER / "id0.parquet"
    if not berkas.exists():
        FOLDER.mkdir(parents=True, exist_ok=True); urllib.request.urlretrieve(ALAMAT, berkas)
    return (pl.scan_parquet(berkas).select("title", "text").filter(pl.col("text").str.len_chars() >= minimum)
            .collect().sample(n, seed=7, shuffle=True) if n else None)

def kalimat(teks):
    return [k for k in (pecah(s) for s in re.split(r"[.!?\n]+", teks)) if len(k) > 4]
