"""Menyiapkan data kunjungan pasien diabetes, dipakai pada beberapa bab."""
import io, urllib.request, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import GroupShuffleSplit

FOLDER = Path(__file__).resolve().parents[1] / "data" / "unduhan" / "diabetes"
ALAMAT = ("https://archive.ics.uci.edu/static/public/296/"
          "diabetes+130-us+hospitals+for+years+1999-2008.zip")
TIDAK_KEMBALI = [11, 13, 14, 19, 20, 21]      # meninggal atau perawatan paliatif
DIBUANG = ["encounter_id", "patient_nbr", "weight", "payer_code", "readmitted"]
KODE = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]

def kelompok_diagnosis(kode):
    """Meringkas kode ICD-9 menjadi delapan kelompok penyakit."""
    if pd.isna(kode) or str(kode)[0] in "EV":
        return "lain"
    n = float(kode)
    if 250 <= n < 251:
        return "diabetes"
    for nama, a, b in (("sirkulasi", 390, 459), ("napas", 460, 519),
                       ("cerna", 520, 579), ("cedera", 800, 999),
                       ("otot", 710, 739), ("kemih", 580, 629)):
        if a <= int(n) <= b:
            return nama
    return "lain"

def muat():
    berkas = FOLDER / "diabetic_data.csv"
    if not berkas.exists():
        isi = urllib.request.urlopen(ALAMAT).read()
        zipfile.ZipFile(io.BytesIO(isi)).extractall(FOLDER)
    d = pd.read_csv(berkas, na_values="?", keep_default_na=False, low_memory=False)
    d = d[~d.discharge_disposition_id.isin(TIDAK_KEMBALI)].reset_index(drop=True)
    y = (d.readmitted == "<30").astype(int)
    X = d.drop(columns=DIBUANG)
    for k in ("diag_1", "diag_2", "diag_3"):
        X[k] = X[k].map(kelompok_diagnosis)
    for k in X.columns:
        if k in KODE or not pd.api.types.is_numeric_dtype(X[k]):
            X[k] = X[k].astype(str).astype("category")
    return X, y, d.patient_nbr, d

def bagi_pasien(X, y, pasien, benih=7):
    """Latih 60%, kalibrasi 20%, uji 20%, tanpa pasien yang sama di dua bagian."""
    latih, sisa = next(GroupShuffleSplit(1, test_size=0.4, random_state=benih)
                       .split(X, y, pasien))
    a, b = next(GroupShuffleSplit(1, test_size=0.5, random_state=benih)
                .split(sisa, groups=pasien.iloc[sisa]))
    return latih, sisa[a], sisa[b]

def model(**kw):
    atur = dict(n_estimators=250, learning_rate=0.04, num_leaves=31,
                min_child_samples=80, colsample_bytree=0.6, subsample=0.8,
                subsample_freq=1, random_state=7, n_jobs=4, verbose=-1)
    return LGBMClassifier(**{**atur, **kw})
