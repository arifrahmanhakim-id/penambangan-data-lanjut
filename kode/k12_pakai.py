"""Memeriksa vektor kata: tetangga terdekat, analogi, pengelompokan, bias, dan kegunaannya untuk sentimen."""
import re
from pathlib import Path
import numpy as np
import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from data_ulasan import muat
DATA = Path(__file__).resolve().parents[1] / "data"
class Vektor:
    def __init__(s, nama):
        z = np.load(DATA / f"vektor_{nama}.npz"); s.kata, V = z["kata"], z["vektor"].astype(np.float32); s.no = {w: i for i, w in enumerate(s.kata)}
        V = V - V.mean(0) if nama == "ppmi" else V; s.V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
    def dekat(s, v, buang=(), n=5):
        q = s.V[:30000] @ (v / np.linalg.norm(v)); q[[s.no[w] for w in buang if s.no[w] < 30000]] = -1; i = np.argsort(-q)[:n]; return [(s.kata[j], q[j]) for j in i]
    def __getitem__(s, w): return s.V[s.no[w]]
M = {"skip-gram": Vektor("skipgram"), "PPMI dan SVD": Vektor("ppmi"), "potongan kata": Vektor("potongan")}
S = M["skip-gram"]
print("kata     lima tetangga terdekat menurut skip-gram")
for w in ("dokter", "bandung", "sepeda", "mahal", "menulis", "bisa"): print(f"{w:<8} " + ", ".join(f"{k} {v:.2f}" for k, v in S.dekat(S[w], [w])))
A = [("jakarta", "indonesia", "tokyo", "jepang"), ("jakarta", "indonesia", "paris", "prancis"), ("jakarta", "indonesia", "bangkok", "thailand"), ("jakarta", "indonesia", "manila", "filipina"), ("jakarta", "indonesia", "roma", "italia"), ("jakarta", "indonesia", "madrid", "spanyol"), ("jakarta", "indonesia", "kairo", "mesir"),
     ("raja", "ratu", "ayah", "ibu"), ("pria", "wanita", "putra", "putri"), ("aktor", "aktris", "raja", "ratu"), ("suami", "istri", "kakek", "nenek"), ("tulis", "menulis", "baca", "membaca"), ("tulis", "penulis", "nyanyi", "penyanyi"), ("ajar", "pelajaran", "kerja", "pekerjaan"), ("jual", "penjual", "beli", "pembeli"),
     ("bandung", "sunda", "yogyakarta", "jawa"), ("besar", "terbesar", "tinggi", "tertinggi"), ("kecil", "terkecil", "panjang", "terpanjang"), ("satu", "pertama", "dua", "kedua"), ("tiga", "ketiga", "empat", "keempat")]
print(f"\nanalogi a:b = c:?   ({len(A)} soal)          teratas   lima teratas")
for nama, m in M.items():
    h = [[k for k, _ in m.dekat(m[b] - m[a] + m[c], [a, b, c])] for a, b, c, d in A]; print(f"{nama:<40} {np.mean([x[0] == q[3] for x, q in zip(h, A)]):9.2f} {np.mean([q[3] in x for x, q in zip(h, A)]):14.2f}")
print("\ncontoh jawaban skip-gram"); [print(f"{a}:{b} = {c}:?   {', '.join(k for k, _ in S.dekat(S[b] - S[a] + S[c], [a, b, c], 3))}") for a, b, c, d in (A[0], A[7], A[11], A[14])]
K = dict(buah="mangga pisang jeruk apel pepaya durian anggur semangka", kota="bandung surabaya medan semarang makassar palembang malang denpasar", hewan="kucing anjing kuda sapi harimau gajah ayam monyet", warna="merah biru hijau kuning hitam putih ungu cokelat", profesi="dokter guru petani pengacara hakim wartawan perawat insinyur", alat="gitar piano biola drum seruling gamelan kendang terompet")
W = [(w, k) for k, s in K.items() for w in s.split()]; g = np.array([k for _, k in W])
print("\n48 kata dari enam golongan: bagian 5 tetangga yang segolongan")
for nama, m in M.items(): V = np.array([m[w] for w, _ in W]); q = V @ V.T; np.fill_diagonal(q, -9); print(f"{nama:<15} {np.mean(g[np.argsort(-q, 1)[:, :5]] == g[:, None]):.3f}")
a = sum(S[w] for w in ("wanita", "perempuan", "ibu", "putri")) - sum(S[w] for w in ("pria", "laki-laki", "ayah", "putra")); a /= np.linalg.norm(a)
print("\nkedudukan profesi pada poros laki-laki (-) dan perempuan (+)"); p = "perawat bidan guru penyanyi dokter penulis hakim petani insinyur nelayan pilot tentara".split(); print("  ".join(f"{w} {S[w] @ a:+.2f}" for w in sorted(p, key=lambda w: -(S[w] @ a))[:6])); print("  ".join(f"{w} {S[w] @ a:+.2f}" for w in sorted(p, key=lambda w: -(S[w] @ a))[6:]))
d = pl.concat([muat(b) for b in ("train", "valid", "test")]); y = d["label"].to_numpy(); T = [re.findall(r"[a-z]+(?:-[a-z]+)*", t.lower()) for t in d["text"]]; C = {}
for t in T:
    for w in set(t): C[w] = C.get(w, 0) + 1
def rerata(m, bobot): return np.array([np.mean([m[w] * (np.log(len(T) / C[w]) if bobot else 1) for w in t if w in m.no] or [np.zeros(100)], 0) for t in T])
def f1(X, buat):
    h = []
    for r in range(5):
        q = np.empty(len(y), object)
        for l, u in StratifiedKFold(5, shuffle=True, random_state=r).split(X, y): q[u] = buat().fit(X[l], y[l]).predict(X[u])
        h.append(f1_score(y, q, average="macro"))
    return np.mean(h)
LR = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000)); G = np.array([" ".join(t) for t in T]); TF = lambda: make_pipeline(TfidfVectorizer(token_pattern=r"\S+", sublinear_tf=True), LogisticRegression(C=10, max_iter=3000))
print(f"\nkata ulasan yang tidak ada di kosakata {np.mean([w not in S.no for w in C]):.2f}\n\nsentimen, seribu teks              F1 makro"); print(f"{'TF-IDF':<34} {f1(G, TF):8.3f}")
for nama, m in M.items(): print(f"{'rata-rata ' + nama:<34} {f1(rerata(m, False), LR):8.3f}")
R = rerata(S, True); print(f"{'rata-rata skip-gram, bobot IDF':<34} {f1(R, LR):8.3f}")
