"""Menyiapkan data 4.424 mahasiswa untuk pengelompokan, tanpa kolom hasil studi akhir."""
import io, urllib.request, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

FOLDER = Path(__file__).resolve().parents[1] / "data" / "unduhan" / "mahasiswa"
ALAMAT = "https://archive.ics.uci.edu/static/public/697/predict+students+dropout+and+academic+success.zip"

def muat():
    """Mengembalikan fitur pengelompokan, data lengkap, dan hasil studi akhir."""
    berkas = FOLDER / "data.csv"
    if not berkas.exists():
        FOLDER.mkdir(parents=True, exist_ok=True)
        zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(ALAMAT).read())).extractall(FOLDER)
    d = pd.read_csv(berkas, sep=";", encoding="utf-8-sig")
    d.columns = d.columns.str.strip()
    F = pd.DataFrame({"usia_log": np.log(d["Age at enrollment"]), "nilai_masuk": d["Admission grade"]})
    for s, t in (("1st", 1), ("2nd", 2)):
        ambil = d[f"Curricular units {s} sem (enrolled)"]
        F[f"lulus_{t}"] = (d[f"Curricular units {s} sem (approved)"] / ambil.where(ambil > 0)).clip(0, 1)
        F[f"ujian_{t}"] = (d[f"Curricular units {s} sem (evaluations)"] / ambil.where(ambil > 0)).clip(0, 4)
    ada = F.notna().all(axis=1)                    # mahasiswa tanpa mata kuliah tidak dikelompokkan
    return F[ada].reset_index(drop=True), d[ada].reset_index(drop=True), d.loc[ada, "Target"].reset_index(drop=True)
