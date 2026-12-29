"""Membaca ulasan dan kabar berbahasa Indonesia dari kumpulan data NusaX."""
import urllib.request
from pathlib import Path
import polars as pl

FOLDER = Path(__file__).resolve().parents[1] / "data" / "unduhan" / "nusax"
ALAMAT = "https://raw.githubusercontent.com/IndoNLP/nusax/main/datasets/sentiment/indonesian/"

def muat(bagian):
    """bagian: train, valid, atau test; kolomnya id, text, dan label."""
    berkas = FOLDER / f"{bagian}.csv"
    if not berkas.exists():
        FOLDER.mkdir(parents=True, exist_ok=True)
        berkas.write_bytes(urllib.request.urlopen(ALAMAT + berkas.name).read())
    return pl.read_csv(berkas)
