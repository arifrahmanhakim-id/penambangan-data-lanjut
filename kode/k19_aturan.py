"""Menemukan aturan urutan pada log kejadian, menguji kestabilannya, dan memantau perubahannya"""
import numpy as np
from data_layanan import muat

d = muat(); kasus = []
for k, g, w in d.group_by("kasus", maintain_order=True).agg("kegiatan", "waktu").iter_rows(): kasus.append((w[0], g, w))
kasus.sort(key=lambda x: x[0]); J = [g for _, g, _ in kasus]; K = sorted({x for g in J for x in g})
def tanggapan(g, a, b):
    """Setiap a kelak diikuti b."""
    i = [t for t, x in enumerate(g) if x == a]
    return None if not i else b in g[i[-1] + 1:]

def pendahulu(g, a, b):
    """b hanya terjadi bila a sudah pernah terjadi."""
    return None if b not in g else a in g[:g.index(b)]

def tak_bersama(g, a, b):
    """a dan b tidak muncul pada kasus yang sama."""
    return None if a not in g else b not in g
POLA = {"diikuti": tanggapan, "didahului": pendahulu, "tak bersama": tak_bersama}
c = ["daftar", "triase", "antibiotik"]; print("contoh kecil, triase diikuti antibiotik", tanggapan(c, "triase", "antibiotik"), "; antibiotik didahului daftar", pendahulu(c, "daftar", "antibiotik"))
def ukur(J, p, a, b): v = [x for x in (POLA[p](g, a, b) for g in J) if x is not None]; return len(v), np.mean(v) if v else np.nan
awal, akhir = J[:525], J[525:]; ada = lambda J, x: np.mean([x in g for g in J]); biasa = {x: ada(awal, x) for x in K}
calon = [(p, a, b, *ukur(awal, p, a, b)) for p in POLA for a in K for b in K if a != b]; aturan = [c for c in calon if c[3] >= 50 and c[4] >= .95]
def menarik(p, a, b, s): dasar = biasa[b] if p == "diikuti" else biasa[a] if p == "didahului" else 1 - biasa[b]; return s - dasar
kuat = [c for c in aturan if menarik(c[0], c[1], c[2], c[4]) >= .1]; print(f"\nkasus {len(J)}, calon aturan {len(calon)}, dipenuhi 95% atau lebih {len(aturan)}, di antaranya melebihi kebiasaan 0,1 atau lebih {len(kuat)}")
baru = [ukur(akhir, *c[:3])[1] for c in aturan]; print(f"pada paruh kedua kasus, {np.mean([b >= .95 for b in baru]):.3f} aturan tetap dipenuhi 95% atau lebih")
print("\naturan yang paling melebihi kebiasaan                              kasus   paruh 1   paruh 2   kebiasaan")
for p, a, b, n, s in sorted(kuat, key=lambda c: -menarik(c[0], c[1], c[2], c[4])):
    x = f"{a} {p} {b}" if p != "didahului" else f"{b} didahului {a}"; print(f"{x:64s} {n:6d} {s:9.3f} {ukur(akhir, p, a, b)[1]:9.3f} {s - menarik(p, a, b, s):11.3f}")
print("\naturan yang paling berubah di antara kedua paruh"); ubah = []
for p, a, b, n, s in calon:
    if p == "diikuti" and n >= 100: m, r = ukur(akhir, p, a, b); m >= 100 and ubah.append((abs(s - r), a, b, s, r, n, m))
for u in sorted(ubah, reverse=True)[:4]: q = (u[3] * u[5] + u[4] * u[6]) / (u[5] + u[6]); print(f"{u[1] + ' diikuti ' + u[2]:50s} {u[3]:.3f} menjadi {u[4]:.3f}, z = {(u[4] - u[3]) / np.sqrt(q * (1 - q) * (1 / u[5] + 1 / u[6])):+.1f}")
def lambat(g, w): return None if "Triase sepsis" not in g or "Antibiotik infus" not in g else (w[g.index("Antibiotik infus")] - w[g.index("Triase sepsis")]).total_seconds() / 3600
L = [(t, x) for t, g, w in kasus if (x := lambat(g, w)) is not None and x >= 0]; print("\nselang triase sepsis ke antibiotik menurut seperempat log"); q = np.array_split(np.arange(len(L)), 4)
for i in q: v = np.array([L[j][1] for j in i]); print(f"{L[i[0]][0]:%m-%Y} sampai {L[i[-1]][0]:%m-%Y} {len(v):5d} kasus, tengah {np.median(v):.2f} jam, paling lambat 1 jam {np.mean(v <= 1):.3f}")
