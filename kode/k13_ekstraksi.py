"""Menarik sentimen, topik, dan kutipan bukti dengan model bahasa lokal, lalu mengukurnya."""
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from bahasa import jawab
from data_ulasan import muat

SKEMA = {"type": "object", "properties": {"sentimen": {"enum": ["positive", "neutral", "negative"]},
         "topik": {"type": "string", "maxLength": 40}, "bukti": {"type": "string", "maxLength": 120}}, "required": ["sentimen", "topik", "bukti"]}
PERINTAH = ("Baca teks berikut, lalu balas hanya dengan JSON berisi tiga kunci. Kunci sentimen berisi positive, neutral, atau negative. "
            "Kunci topik berisi satu sampai tiga kata. Kunci bukti berisi kutipan persis dari teks, paling banyak delapan kata.\n\nTeks: ")
d = muat("test").head(100)
teks, label = d["text"].to_list(), d["label"].to_list()
simpan = Path("../data/ekstraksi.json")
if not simpan.exists():
    hasil = {}
    for nama, skema in (("perintah saja", None), ("dengan skema", SKEMA)):
        t = time.perf_counter()
        with ThreadPoolExecutor(2) as kerja:
            hasil[nama] = list(kerja.map(lambda x: jawab(PERINTAH + x, 100, skema), teks))
        hasil[nama + " detik"] = (time.perf_counter() - t) / len(teks)
    simpan.write_text(json.dumps(hasil, ensure_ascii=False, indent=1), encoding="utf-8")
hasil = json.loads(simpan.read_text(encoding="utf-8"))
rata = lambda x: re.sub(r"\W+", " ", x.lower()).strip()
print("cara             JSON sah  sentimen sah  sentimen benar  bukti ada  detik/teks")
for nama in ("perintah saja", "dengan skema"):
    urai = []
    for x in hasil[nama]:
        try:
            urai.append(json.loads(re.sub(r"^```(json)?|```$", "", x.strip()).strip()))
        except json.JSONDecodeError:
            urai.append(None)
    sah = [isinstance(u, dict) and {"sentimen", "topik", "bukti"} <= set(u) for u in urai]
    pilih = [s and u["sentimen"] in ("positive", "neutral", "negative") for s, u in zip(sah, urai)]
    benar = [p and u["sentimen"] == y for p, u, y in zip(pilih, urai, label)]
    bukti = [s and len(rata(str(u["bukti"]))) > 0 and rata(str(u["bukti"])) in rata(t) for s, u, t in zip(sah, urai, teks)]
    r = lambda x: sum(x) / len(x)
    print(f"{nama:<16} {r(sah):8.2f} {r(pilih):13.2f} {r(benar):15.2f} {r(bukti):10.2f} {hasil[nama + ' detik']:11.1f}")
print("\nsebenarnya    dijawab positive   neutral   negative")
for y in ("positive", "neutral", "negative"):
    b = [u["sentimen"] for u, l in zip(urai, label) if l == y]
    print(f"{y:<12} {b.count('positive'):17d} {b.count('neutral'):9d} {b.count('negative'):10d}")
print("\ncontoh bukti yang tidak ada di teks")
for u, t, b in [(u, t, b) for u, t, b in zip(urai, teks, bukti) if not b][:2]:
    print(f"teks : {t[:74]}\nbukti: {u['bukti'][:74]}")
