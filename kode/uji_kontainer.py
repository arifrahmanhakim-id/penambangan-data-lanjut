"""Uji kontainer dari luar: layanan siap, jawabannya sama dengan model asli, dan masukan keliru ditolak.
Pakai: python uji_kontainer.py [alamat], bawaannya http://127.0.0.1:8000"""
import json, sys, time, urllib.error, urllib.request
import joblib, numpy as np, pandas as pd
from k23_beban import ISI
from k23_latih import RUMAH

ALAMAT = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
def panggil(jalur, isi=None):
    """Kembalikan kode status dan isi jawaban, termasuk ketika permintaan ditolak."""
    r = urllib.request.Request(ALAMAT + jalur, isi and json.dumps(isi).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=60) as j: return j.status, json.load(j)
    except urllib.error.HTTPError as e: return e.code, json.load(e)
if __name__ == "__main__":
    kartu = json.loads((RUMAH / "aktif.json").read_text(encoding="utf-8")); model = joblib.load(RUMAH / kartu["berkas"])
    for _ in range(60):
        try: s, j = panggil("/sehat"); break
        except OSError: time.sleep(1)
    print("layanan siap:", j["siap"], "| versi sama:", j["versi"] == kartu["versi"])
    acak, dasar, beda, ms = np.random.default_rng(23), json.loads(ISI), [], []
    for _ in range(200):
        x = {**dasar, "usia_masuk": int(acak.integers(17, 50)), "nilai_masuk": int(acak.integers(95, 190)), "lulus_1": int(acak.integers(0, 7)), "lulus_2": int(acak.integers(0, 7))}
        t = time.perf_counter(); s, j = panggil("/ramal", x); ms.append((time.perf_counter() - t) * 1000)
        beda.append(abs(j["peluang"] - model.predict_proba(pd.DataFrame([x])[kartu["kolom"]].astype(float))[0, 1]))
    print(f"{len(beda)} permintaan, selisih peluang terbesar dari model asli {max(beda):.5f}")
    print("usia 7 tahun, status", panggil("/ramal", {**dasar, "usia_masuk": 7})[0])
    print("kolom asing, status", panggil("/ramal", {**dasar, "nama": "x"})[0])
    print(f"waktu tengah {np.median(ms):.0f} ms", file=sys.stderr)
