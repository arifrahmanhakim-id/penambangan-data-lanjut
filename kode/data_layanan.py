"""Membaca log kejadian pasien sepsis menjadi tabel satu baris per kejadian."""
import gzip, re, urllib.request
from pathlib import Path
import polars as pl

BERKAS = Path(__file__).resolve().parents[1] / "data" / "unduhan" / "sepsis" / "Sepsis Cases - Event Log.xes.gz"
ALAMAT = "https://data.4tu.nl/file/33632f3c-5c48-40cf-8d8f-2db57f5a6ce7/643dccf2-985a-459e-835c-a82bce1c0339"
ISTILAH = {"ER Registration": "Pendaftaran IGD", "ER Triage": "Triase", "ER Sepsis Triage": "Triase sepsis", "Leucocytes": "Uji leukosit",
           "CRP": "Uji CRP", "LacticAcid": "Uji laktat", "IV Liquid": "Cairan infus", "IV Antibiotics": "Antibiotik infus",
           "Admission NC": "Masuk ruang rawat", "Admission IC": "Masuk ruang intensif", "Return ER": "Kembali ke IGD",
           **{f"Release {h}": f"Pulang {h}" for h in "ABCDE"}}

def muat():
    """Kolom kasus, kegiatan, waktu, dan unit; urut menurut catatan aslinya."""
    if not BERKAS.exists():
        BERKAS.parent.mkdir(parents=True, exist_ok=True)
        BERKAS.write_bytes(urllib.request.urlopen(ALAMAT).read())
    teks = gzip.open(BERKAS).read().decode("utf-8")
    baris = []
    for jejak in teks.split("<trace>")[1:]:
        kasus = re.search(r'concept:name" value="([^"]*)"', jejak.split("<event>")[0])[1]
        for k in jejak.split("<event>")[1:]:
            ambil = lambda kunci: re.search(kunci + r'" value="([^"]*)"', k)[1]
            baris.append((kasus, ISTILAH[ambil("concept:name")], ambil("time:timestamp"), ambil("org:group")))
    d = pl.DataFrame(baris, schema=["kasus", "kegiatan", "waktu", "unit"], orient="row")
    return d.with_columns(pl.col("waktu").str.to_datetime("%+", time_zone="Europe/Amsterdam")).sort("waktu", maintain_order=True).sort("kasus", maintain_order=True)

if __name__ == "__main__":
    d = muat()
    print(f"kejadian {d.height}, kasus {d['kasus'].n_unique()}, kegiatan {d['kegiatan'].n_unique()}")
    print(d["kegiatan"].value_counts(sort=True))
