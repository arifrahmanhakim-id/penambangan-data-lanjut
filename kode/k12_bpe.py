"""Penggabungan pasangan huruf (byte pair encoding) dari nol."""
from collections import Counter
from korpus import artikel, pecah
def latih(C, n, cetak=0):
    """C: banyaknya setiap kata; hasilnya daftar penggabungan berurutan."""
    K = {w: tuple(w) + ("_",) for w in C}; G = []
    P, letak = Counter(), {}
    for w, k in K.items():
        for p in zip(k, k[1:]): P[p] += C[w]; letak.setdefault(p, set()).add(w)
    for i in range(n):
        p = max(P, key=lambda q: (P[q], q)); G.append(p)
        if i < cetak: print(f"{i + 1:7d}   {p[0]} + {p[1]:<6} {P[p]:8d}")
        for w in list(letak.pop(p)):
            k = K[w]
            for q in zip(k, k[1:]): P[q] -= C[w]
            K[w] = k = gabung(k, p)
            for q in zip(k, k[1:]): P[q] += C[w]; letak.setdefault(q, set()).add(w)
        del P[p]
    return G
def gabung(k, p):
    h, i = [], 0
    while i < len(k):
        if k[i:i + 2] == p: h.append(p[0] + p[1]); i += 2
        else: h.append(k[i]); i += 1
    return tuple(h)
def potong(w, G):
    k = tuple(w) + ("_",)
    for p in G: k = gabung(k, p)
    return k
print("contoh kecil: makan 5, makanan 3, minum 4, minuman 2\nlangkah   pasangan    banyaknya")
latih({"makan": 5, "makanan": 3, "minum": 4, "minuman": 2}, 6, 6)
C = Counter(w for t in artikel(8000)["text"] for w in pecah(t)); C = Counter({w: n for w, n in C.items() if n >= 3})
G = latih(C, 4000)
print("\npenggabungan   rata-rata potongan per kata"); 
s = C.most_common(20000)
for n in (0, 500, 2000, 4000):
    print(f"{n:12d} {sum(len(potong(w, G[:n])) * c for w, c in s[::20]) / sum(c for _, c in s[::20]):20.2f}")
print("\nkata                      potongan")
for w in ("pendidikan", "mempertanggungjawabkan", "ketidakpastian", "kecerdasan", "mengunggah", "wkwkwk"): print(f"{w:<25} {' | '.join(potong(w, G))}")
