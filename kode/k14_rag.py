"""Menjawab pertanyaan dengan dan tanpa pasal yang ditemukan, lalu memeriksa jawabannya."""
import json
import re
import time
from pathlib import Path
import numpy as np
from bahasa import jawab, vektor
from k14_cari import VP, asal, nomor, penggal, semua, teks
from tanya_uu import SOAL, TANPA_JAWABAN

DENGAN = ("Jawab pertanyaan hanya berdasarkan pasal di bawah ini, "
          "dalam satu atau dua kalimat, dan sebutkan nomor pasalnya. "
          "Bila jawabannya tidak ada di sana, tulis TIDAK DITEMUKAN.\n\n"
          "{pasal}\n\nPertanyaan: {tanya}")
PAKSA = ("Jawab pertanyaan berdasarkan pasal di bawah ini, dalam satu atau dua kalimat, "
         "dan sebutkan nomor pasalnya.\n\n{pasal}\n\nPertanyaan: {tanya}")
TANPA = "Jawab pertanyaan tentang Undang-Undang Pelindungan Data Pribadi Indonesia dalam satu atau dua kalimat.\n\nPertanyaan: {tanya}"
def konteks(tanya, q, banyak=3):
    """Tiga pasal teratas, masing-masing dipotong di sekitar penggalan yang paling cocok."""
    s = semua(tanya, q)["gabungan + peringkat ulang"]; a = np.argsort(-s, kind="stable")[:banyak]; sim = VP @ q; isi = []
    for i in a:
        j = max(np.flatnonzero(asal == i), key=lambda j: sim[j]); w = teks[i].split(); m = 45 * (j - np.flatnonzero(asal == i)[0])
        isi.append(f"Pasal {nomor[i]}: " + " ".join(w[max(0, m - 30):m + 90]))
    return [int(nomor[i]) for i in a], "\n\n".join(isi)
pilih = [(t, p, k) for t, p, k in SOAL if k and not re.match("ya|tidak", k)]
simpan = Path("../data/jawaban_uu.json")
if not simpan.exists():
    semua_tanya = [t for t, _, _ in pilih] + TANPA_JAWABAN; Q = vektor(semua_tanya); catat = []
    for t, q in zip(semua_tanya, Q):
        a, isi = konteks(t, q); m = time.perf_counter()
        catat.append({"tanya": t, "pasal": a, "dengan": jawab(DENGAN.format(pasal=isi, tanya=t), 90), "detik": time.perf_counter() - m, "tanpa": jawab(TANPA.format(tanya=t), 90)})
    simpan.write_text(json.dumps(catat, ensure_ascii=False, indent=1), encoding="utf-8")
catat = json.loads(simpan.read_text(encoding="utf-8"))
if "paksa" not in catat[0]:                                               # perintah kedua: tanpa jalan keluar
    for c, q in zip(catat, vektor([c["tanya"] for c in catat])): c["paksa"] = jawab(PAKSA.format(pasal=konteks(c["tanya"], q)[1], tanya=c["tanya"]), 90)
    simpan.write_text(json.dumps(catat, ensure_ascii=False, indent=1), encoding="utf-8")
C = json.loads(simpan.read_text(encoding="utf-8")); A, B = C[:len(pilih)], C[len(pilih):]
def ada(kunci, x):
    x = re.sub(r"\s+", " ", x.lower()); return any(re.search(r"(?<!\w)" + re.escape(k) + r"(?!\w)", x) for k in kunci.split("|"))
kosong = lambda x: "TIDAK DITEMUKAN" in x.upper()
dapat = np.array([p in c["pasal"] for (_, p, _), c in zip(pilih, A)])
if __name__ == "__main__":
    print(f"pertanyaan berjawaban {len(A)}, tanpa jawaban {len(B)}, detik per jawaban {np.mean([c['detik'] for c in C]):.0f}")
    print(f"pasal yang benar ikut diberikan {dapat.mean():.2f}\n")
    print("cara menjawab                  fakta kunci  pasal disebut  menyerah  salah/kurang")
    for nama, k in (("tanpa pasal", "tanpa"), ("dengan pasal, boleh menyerah", "dengan"), ("dengan pasal, harus menjawab", "paksa")):
        benar = np.array([ada(s[2], c[k]) for s, c in zip(pilih, A)]); diam = np.array([kosong(c[k]) for c in A]) & ~benar
        kutip = np.array([re.search(rf"[Pp]asal:? {p}\b", c[k]) is not None for (_, p, _), c in zip(pilih, A)])
        print(f"{nama:<30} {benar.mean():11.2f} {kutip.mean():14.2f} {diam.mean():9.2f} {(~benar & ~diam).mean():13.2f}")
    print("\npertanyaan tanpa jawaban yang ditolak: " + ", ".join(f"{n} {np.mean([kosong(c[k]) for c in B]):.2f}" for n, k in (("boleh menyerah", "dengan"), ("harus menjawab", "paksa"))))
