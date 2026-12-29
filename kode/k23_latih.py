"""Melatih, mencatat, dan menaikkan model peringatan putus kuliah bila lolos syarat."""
import hashlib, json, sys, time
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import sklearn
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from data_mahasiswa import muat

RUMAH = Path(__file__).resolve().parents[1] / "data" / "layanan"
KOLOM = {"usia_masuk": "Age at enrollment", "nilai_masuk": "Admission grade", "ambil_1": "Curricular units 1st sem (enrolled)", "lulus_1": "Curricular units 1st sem (approved)",
         "nilai_1": "Curricular units 1st sem (grade)", "ambil_2": "Curricular units 2nd sem (enrolled)", "lulus_2": "Curricular units 2nd sem (approved)",
         "nilai_2": "Curricular units 2nd sem (grade)", "biaya_lunas": "Tuition fees up to date", "beasiswa": "Scholarship holder"}
def data():
    _, d, hasil = muat(); X = d[list(KOLOM.values())].set_axis(list(KOLOM), axis=1).astype(float); y = (hasil == "Dropout").astype(int)
    isi = X.assign(y=y).to_csv(index=False).encode()
    sidik = hashlib.sha256(isi).hexdigest()[:12]
    A, S, ya, ys = train_test_split(X, y, test_size=0.4, random_state=7, stratify=y); V, U, yv, yu = train_test_split(S, ys, test_size=0.5, random_state=7, stratify=ys)
    return A, ya, V, yv, U, yu, sidik
CALON = {"regresi logistik": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
         "LightGBM kecil": lambda: LGBMClassifier(n_estimators=120, learning_rate=0.05, num_leaves=7, min_child_samples=40, random_state=7, n_jobs=1, verbose=-1),
         "LightGBM besar": lambda: LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=10, random_state=7, n_jobs=1, verbose=-1)}
if __name__ == "__main__":
    RUMAH.mkdir(parents=True, exist_ok=True); A, ya, V, yv, U, yu, sidik = data(); terbaik = None
    print(f"data {sidik}, latih {len(A)}, validasi {len(V)}, uji {len(U)}\n\npercobaan            AP validasi   ROC-AUC   ukuran (kB)   ms per baris")
    for nama, buat in CALON.items():
        m = buat().fit(A, ya); p = m.predict_proba(V)[:, 1]; b = RUMAH / f"{nama.replace(' ', '_')}.joblib"; joblib.dump(m, b)
        t = time.perf_counter(); [m.predict_proba(V.iloc[[i]]) for i in range(100)]; ms = (time.perf_counter() - t) * 10
        catat = {"waktu": datetime.now(timezone.utc).isoformat(timespec="seconds"), "nama": nama, "data": sidik, "sklearn": sklearn.__version__, "ap": average_precision_score(yv, p), "auc": roc_auc_score(yv, p), "berkas": b.name, "ms": ms}
        with open(RUMAH / "percobaan.jsonl", "a", encoding="utf-8") as f: f.write(json.dumps(catat, ensure_ascii=False) + "\n")
        print(f"{nama:<20} {catat['ap']:11.3f} {catat['auc']:9.3f} {b.stat().st_size / 1024:13.0f} {ms:14.1f}")
        if terbaik is None or catat["ap"] > terbaik["ap"] + 0.005: terbaik = {**catat, "model": m}
    m = terbaik.pop("model"); p = m.predict_proba(V)[:, 1]; u = m.predict_proba(U)[:, 1]
    kartu = {**terbaik, "versi": f"{sidik}-{terbaik['berkas'].split('.')[0]}", "ambang": float(np.quantile(p, 0.7)), "kolom": list(KOLOM), "ap_uji": average_precision_score(yu, u),
             "batas": {k: [float(A[k].min()), float(A[k].max())] for k in KOLOM}, "contoh": A.sample(500, random_state=7).round(4).to_dict("list")}
    (RUMAH / "aktif.json").write_text(json.dumps(kartu, ensure_ascii=False), encoding="utf-8")
    print(f"\ndinaikkan: {terbaik['nama']} (yang lebih rumit harus unggul 0,005)\nAP uji {kartu['ap_uji']:.3f}, ambang {kartu['ambang']:.3f}")
