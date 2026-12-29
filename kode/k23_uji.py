"""Pengujian layanan sebelum dirilis: bentuk, perilaku, dan kecepatan."""
import time
import numpy as np
from fastapi.testclient import TestClient
from k23_latih import data
from k23_layanan import app, keadaan

_, _, _, _, U, yu, _ = data()
baris = [{k: (int(v) if k not in ("usia_masuk", "nilai_masuk", "nilai_1", "nilai_2") else v) for k, v in r.items()} for r in U.to_dict("records")]
hasil = []
def periksa(nama, benar): hasil.append(benar); print(f"{'lolos' if benar else 'GAGAL'}  {nama}")
with TestClient(app) as c:
    b = baris[0]; kirim = lambda **u: c.post("/ramal", json={**b, **u})
    periksa("layanan siap dan menyebut versi model", c.get("/sehat").json()["siap"])
    periksa("masukan yang sah dijawab", kirim().status_code == 200)
    periksa("nilai di luar batas ditolak (usia 250)", kirim(usia_masuk=250).status_code == 422)
    periksa("kolom yang tidak dikenal ditolak", kirim(gaji=5).status_code == 422)
    periksa("kolom yang kurang ditolak", c.post("/ramal", json={k: v for k, v in b.items() if k != "nilai_1"}).status_code == 422)
    periksa("teks pada kolom angka ditolak", kirim(nilai_masuk="tinggi").status_code == 422)
    periksa("masukan sama menghasilkan jawaban sama", kirim().json() == kirim().json())
    p = np.array([c.post("/ramal", json=x).json()["peluang"] for x in baris[:300]]); langsung = keadaan["model"].predict_proba(U.iloc[:300])[:, 1]
    periksa("jawaban layanan sama dengan model asli", np.abs(p - langsung).max() < 1e-4)
    naik = [c.post("/ramal", json={**x, "lulus_2": min(x["lulus_2"] + 3, 30), "ambil_2": min(x["ambil_2"] + 3, 30), "nilai_2": max(x["nilai_2"], 14.0)}).json()["peluang"] for x in baris[:300]]
    n = (np.array(naik) <= p + 0.02).mean(); periksa(f"lulus lebih banyak tidak menaikkan risiko ({n:.0%} kasus)", n >= 0.95)
    def satu(x): t = time.perf_counter(); c.post("/ramal", json=x); return (time.perf_counter() - t) * 1000
    ms = [satu(x) for x in baris[:300]]
    periksa("persentil 95 di bawah 100 ms", np.quantile(ms, 0.95) < 100)
print(f"\n{sum(hasil)} dari {len(hasil)} pengujian lolos")
