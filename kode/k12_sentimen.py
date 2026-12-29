"""Pengaruh setiap langkah pengolahan teks terhadap penggolongan sentimen."""
import re
import numpy as np
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from data_ulasan import muat
import polars as pl

d = pl.concat([muat(b) for b in ("train", "valid", "test")]); t, y = d["text"].to_list(), d["label"].to_numpy()
buang, dasar = set(StopWordRemoverFactory().get_stop_words()), StemmerFactory().create_stemmer()
SANGKAL = {"tidak", "bukan", "belum", "jangan", "kurang", "tak", "nggak", "gak", "ga", "enggak"}
print(f"teks {len(t)}, kata buang {len(buang)}, kata sangkal di dalamnya: {', '.join(sorted(SANGKAL & buang))}")
simpan = {}
def akar(w): return simpan.setdefault(w, dasar.stem(w))
def olah(s, huruf=True, buangan=(), stem=False, sangkal=False):
    w = re.findall(r"\w+", s.lower() if huruf else s)
    if sangkal:
        h, sisa = [], 0
        for k in w:
            h.append("tidak_" + k if sisa else k); sisa = 2 if k in SANGKAL else max(sisa - 1, 0)
        w = h
    return " ".join(akar(k) if stem else k for k in w if k not in buangan)
def ukur(teks, buat):
    h = []
    for r in range(5):
        q = np.empty(len(y), object)
        for l, u in StratifiedKFold(5, shuffle=True, random_state=r).split(teks, y): q[u] = buat().fit(teks[l], y[l]).predict(teks[u])
        h.append(f1_score(y, q, average="macro"))
    return np.mean(h)
V = lambda ng=(1, 1): TfidfVectorizer(token_pattern=r"\S+", lowercase=False, ngram_range=ng, sublinear_tf=True)
LR = lambda ng=(1, 1): lambda: make_pipeline(V(ng), LogisticRegression(C=10, max_iter=2000))
print("\npengolahan                          kosakata   F1 makro")
S = {"apa adanya": dict(huruf=False), "huruf kecil": {}, "+ kata buang": dict(buangan=buang), "+ kata buang, sangkal disimpan": dict(buangan=buang - SANGKAL),
     "+ kata dasar": dict(stem=True), "+ penanda sangkal": dict(sangkal=True)}
for n, k in S.items():
    T = np.array([olah(s, **k) for s in t]); print(f"{n:<35} {len({w for s in T for w in s.split()}):8d} {ukur(T, LR()):10.3f}")
T = np.array([olah(s) for s in t])
print("\nmodel dan satuan                    F1 makro")
for n, b in (("Naive Bayes, kata", lambda: make_pipeline(CountVectorizer(token_pattern=r"\S+"), MultinomialNB(alpha=0.5))), ("Naive Bayes, kata dan pasangan", lambda: make_pipeline(CountVectorizer(token_pattern=r"\S+", ngram_range=(1, 2)), MultinomialNB(alpha=0.5))),
             ("Regresi logistik, kata", LR()), ("Regresi logistik, kata dan pasangan", LR((1, 2))), ("SVM linear, kata dan pasangan", lambda: make_pipeline(V((1, 2)), LinearSVC(C=0.5))),
             ("Regresi logistik, 3-5 huruf", lambda: make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True), LogisticRegression(C=10, max_iter=2000)))):
    print(f"{n:<35} {ukur(T, b):8.3f}")
m = LR()().fit(T, y); n = np.array(m[0].get_feature_names_out())
print("\nkata dengan bobot terbesar"); [print(f"{k:<9}", ", ".join(n[np.argsort(-w)[:7]])) for k, w in zip(m[1].classes_, m[1].coef_)]
