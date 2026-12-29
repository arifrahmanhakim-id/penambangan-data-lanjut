"""Menghemat waktu layanan dan membuktikan bahwa pelatihan dapat diulang."""
import hashlib, json, shutil, tempfile, time
from pathlib import Path
import joblib
import numpy as np
from k23_latih import CALON, RUMAH, data

A, ya, V, yv, U, yu, sidik = data(); kartu = json.loads((RUMAH / "aktif.json").read_text(encoding="utf-8")); m = joblib.load(RUMAH / kartu["berkas"])
print("baris per panggilan   milidetik per panggilan   baris per detik")
for n in (1, 10, 100, 1000, 10000):
    X = U.sample(n, replace=True, random_state=7); ulang = 100 if n < 1000 else 20; m.predict_proba(X); w = []
    for _ in range(ulang): t = time.perf_counter(); m.predict_proba(X); w.append(time.perf_counter() - t)
    print(f"{n:<21d} {np.median(w) * 1000:23.1f} {n / np.median(w):17.0f}")

def cap(model): return hashlib.sha256(model.predict_proba(U).round(10).tobytes()).hexdigest()[:10]
print("\ndilatih dua kali         cap jawaban pertama   cap jawaban kedua")
for nama, buat in CALON.items(): print(f"{nama:<24} {cap(buat().fit(A, ya)):>19} {cap(buat().fit(A, ya)):>19}")
i = np.random.default_rng(1).permutation(len(A)); print(f"baris latih diacak       {cap(CALON['LightGBM kecil']().fit(A.iloc[i], ya.iloc[i])):>19}   (LightGBM kecil)")

with tempfile.TemporaryDirectory() as f:
    f = Path(f); riwayat = []
    def naikkan(nama):
        """Penunjuk ditulis ke berkas sementara, lalu ditukar dalam satu langkah."""
        s = f / "aktif.tmp"; s.write_text(json.dumps({"berkas": nama, "naik": time.time()}), encoding="utf-8"); s.replace(f / "aktif.json"); riwayat.append(nama)
    for b in ("regresi_logistik.joblib", "LightGBM_kecil.joblib"): shutil.copy(RUMAH / b, f / b)
    aktif = lambda: json.loads((f / "aktif.json").read_text(encoding="utf-8"))["berkas"]
    naikkan("regresi_logistik.joblib"); awal = cap(joblib.load(f / aktif())); naikkan("LightGBM_kecil.joblib"); baru = cap(joblib.load(f / aktif()))
    t = time.perf_counter(); naikkan(riwayat[-2]); kini = cap(joblib.load(f / aktif())); t = time.perf_counter() - t
    print(f"\nversi awal {awal}, versi baru {baru}, setelah dikembalikan {kini}\npengembalian sama dengan versi awal: {'ya' if kini == awal else 'tidak'}, lamanya di bawah satu detik: {'ya' if t < 1 else 'tidak'}")
