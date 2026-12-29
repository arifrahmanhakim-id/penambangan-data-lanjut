"""Perhatian dari nol, isi setiap lapis model bahasa, dan perpindahan ke bahasa daerah."""
import urllib.request
import numpy as np
import polars as pl
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from transformers import AutoModel, AutoTokenizer
from data_ulasan import ALAMAT, FOLDER, muat

def perhatian(Q, K, V):
    """Setiap kata mengambil campuran isi kata lain menurut kecocokannya."""
    S = Q @ K.T / np.sqrt(K.shape[1]); W = np.exp(S - S.max(1, keepdims=True)); W /= W.sum(1, keepdims=True)
    return W @ V, W
X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]); Z, W = perhatian(X, X, X)
print("bobot perhatian kata ketiga", W[2].round(3), "hasil", Z[2].round(3))

NAMA = "intfloat/multilingual-e5-small"; tok, m = AutoTokenizer.from_pretrained(NAMA), AutoModel.from_pretrained(NAMA).eval(); torch.set_num_threads(2)
def lapis(T):
    """Rata-rata vektor kata pada setiap lapis; hasilnya teks x lapis x 384."""
    h = [None] * len(T); urut = np.argsort([len(t) for t in T])
    with torch.no_grad():
        for i in range(0, len(T), 32):
            k = urut[i:i + 32]; b = tok(["query: " + T[j] for j in k], padding=True, truncation=True, max_length=512, return_tensors="pt"); w = b["attention_mask"][..., None].float()
            L = torch.stack([(s * w).sum(1) / w.sum(1) for s in m(**b, output_hidden_states=True).hidden_states], 1).numpy()
            for j, v in zip(k, L): h[j] = v / np.linalg.norm(v, axis=1, keepdims=True)
    return np.array(h)
def daerah(bahasa, bagian="test"):
    p = FOLDER / f"{bahasa}_{bagian}.csv"
    if not p.exists(): p.write_bytes(urllib.request.urlopen(ALAMAT.replace("indonesian", bahasa) + f"{bagian}.csv").read())
    return pl.read_csv(p)
latih, uji = muat("train"), muat("test"); y, u = latih["label"].to_numpy(), uji["label"].to_numpy(); A, B = lapis(latih["text"].to_list()), lapis(uji["text"].to_list())
f = lambda P, Q, v: f1_score(v, LogisticRegression(C=30, max_iter=3000).fit(P, y).predict(Q), average="macro")
print("\nlapis   F1 makro"); [print(f"{k:5d} {f(A[:, k], B[:, k], u):10.3f}") for k in (0, 2, 4, 6, 8, 10, 12)]
v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(latih["text"]); H = LogisticRegression(C=10, max_iter=3000).fit(v.transform(latih["text"]), y); M = LogisticRegression(C=30, max_iter=3000).fit(A[:, -1], y)
print("\ndilatih dengan 500 teks Indonesia saja (F1 makro)\nbahasa uji      potongan per kata   hitungan kata   embedding")
for nama, b in (("Indonesia", "indonesian"), ("Jawa", "javanese"), ("Sunda", "sundanese"), ("Minang", "minangkabau"), ("Batak Toba", "toba_batak")):
    d = uji if b == "indonesian" else daerah(b); T, l = d["text"].to_list(), d["label"].to_numpy(); E = B[:, -1] if b == "indonesian" else lapis(T)[:, -1]
    print(f"{nama:<15} {sum(len(tok.tokenize(t)) for t in T) / sum(len(t.split()) for t in T):16.2f} {f1_score(l, H.predict(v.transform(T)), average='macro'):15.3f} {f1_score(l, M.predict(E), average='macro'):11.3f}", flush=True)
for t in ("pelayanannya", "mempertanggungjawabkan"): print(("\n" if t[0] == "p" else "") + t, "->", " ".join(tok.tokenize(t)))
