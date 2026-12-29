"""Peta proses, ragam jalur, pemeriksaan kesesuaian, dan kemacetan dari log kejadian."""
from collections import Counter
import numpy as np
import polars as pl
from data_layanan import muat

d = muat()
J = {k: (g, w) for k, g, w in d.group_by("kasus", maintain_order=True).agg("kegiatan", "waktu").iter_rows()}
UJI = {"Uji leukosit", "Uji CRP", "Uji laktat"}
print(f"kejadian {d.height}, kasus {len(J)}, kegiatan {d['kegiatan'].n_unique()}, kejadian per kasus tengah {np.median([len(g) for g, _ in J.values()]):.0f}")
V = Counter(tuple(g) for g, _ in J.values())
V2 = Counter(tuple(x for x in g if x not in UJI) for g, _ in J.values())
print(f"jalur berbeda {len(V)}, yang hanya dilalui satu kasus {sum(v == 1 for v in V.values())}")
print(f"tanpa uji laboratorium: jalur berbeda {len(V2)}, sepuluh teratas mencakup {sum(v for _, v in V2.most_common(10)) / len(J):.3f}")
print("\njalur tersering tanpa uji laboratorium                                     kasus")
for g, v in V2.most_common(4):
    pendek = " > ".join(x.replace("Pendaftaran IGD", "Daftar").replace("Triase sepsis", "Sepsis").replace("Cairan infus", "Cairan").replace("Antibiotik infus", "Antibiotik").replace("Masuk ruang rawat", "Rawat").replace("Kembali ke IGD", "Kembali") for x in g)
    print(f"{pendek:<75} {v:4d}")

E = Counter((a, b) for g, _ in J.values() for a, b in zip(g, g[1:]))
def ketergantungan(a, b): return (E[a, b] - E[b, a]) / (E[a, b] + E[b, a] + 1)
print(f"\nhubungan langsung {len(E)}, yang dilalui 50 kali atau lebih {sum(v >= 50 for v in E.values())}")
print("dari                 ke                    banyak  ketergantungan")
for a, b in (("Pendaftaran IGD", "Triase"), ("Triase", "Triase sepsis"), ("Cairan infus", "Antibiotik infus"), ("Uji leukosit", "Uji CRP"), ("Uji CRP", "Uji leukosit")):
    print(f"{a:<20} {b:<20} {E[a, b]:7d} {ketergantungan(a, b):15.2f}")

if __name__ == "__main__":
    def pertama(k, x):
        g, w = J[k]; return w[g.index(x)] if x in g else None
    def cek(nama, syarat, langgar):
        m = [k for k in J if syarat(k)]; n = sum(langgar(k) for k in m)
        print(f"{nama:<52} {len(m):6d} {n:8d} {n / len(m):8.3f}")
    print("\naturan                                                kasus  melanggar   bagian")
    ada = lambda x: lambda k: pertama(k, x) is not None
    cek("kasus dimulai dengan pendaftaran", lambda k: True, lambda k: J[k][0][0] != "Pendaftaran IGD")
    cek("triase dilakukan sebelum triase sepsis", ada("Triase sepsis"), lambda k: pertama(k, "Triase") is None or pertama(k, "Triase") > pertama(k, "Triase sepsis"))
    cek("laktat diperiksa sebelum antibiotik", ada("Antibiotik infus"), lambda k: pertama(k, "Uji laktat") is None or pertama(k, "Uji laktat") > pertama(k, "Antibiotik infus"))
    sejam = lambda batas: lambda k: (pertama(k, "Antibiotik infus") - pertama(k, "Triase sepsis")).total_seconds() > batas * 3600
    keduanya = lambda k: ada("Antibiotik infus")(k) and ada("Triase sepsis")(k)
    cek("antibiotik paling lambat 1 jam sesudah triase sepsis", keduanya, sejam(1))
    cek("antibiotik paling lambat 3 jam sesudah triase sepsis", keduanya, sejam(3))
    print("\nselang (jam)                                  kasus  tengah  persentil 90")
    for a, b in (("Pendaftaran IGD", "Triase"), ("Triase", "Triase sepsis"), ("Triase sepsis", "Antibiotik infus"), ("Antibiotik infus", "Masuk ruang rawat")):
        s = np.array([(pertama(k, b) - pertama(k, a)).total_seconds() / 3600 for k in J if ada(a)(k) and ada(b)(k)]); s = s[s >= 0]
        print(f"{a + ' ke ' + b:<45} {len(s):5d} {np.median(s):7.2f} {np.quantile(s, 0.9):13.2f}")
