"""Klasifikasi teks dari embedding dan dari hitungan kata, dengan contoh berlabel yang makin banyak."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from bahasa import vektor
from data_ulasan import muat

latih, uji = muat("train"), muat("test")
A, B = vektor(latih["text"].to_list()), vektor(uji["text"].to_list())
y, u = latih["label"].to_numpy(), uji["label"].to_numpy()
print(f"teks latih {len(y)}, teks uji {len(u)}, panjang vektor {A.shape[1]}")
def tfidf(i):
    v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(latih["text"].to_numpy()[i])
    return v.transform(latih["text"].to_numpy()[i]), v.transform(uji["text"].to_list())
print("\ncontoh berlabel    hitungan kata   embedding      (F1 makro, rata-rata 10 undian)")
for n in (30, 100, 250, 500):
    a, h = np.random.default_rng(7), []
    for _ in range(1 if n == 500 else 10):
        i = a.permutation(len(y))[:n]; X, Z = tfidf(i)
        h.append([f1_score(u, LogisticRegression(C=c, max_iter=2000).fit(P, y[i]).predict(Q), average="macro") for P, Q, c in ((X, Z, 10), (A[i], B, 30))])
    print(f"{n:<18} {np.mean(h, 0)[0]:13.3f} {np.mean(h, 0)[1]:11.3f}")
a = np.array([["pelayanannya cepat dan ramah", "stafnya sigap melayani", "makanannya hambar"]]).ravel().tolist()
S = vektor(a); t = TfidfVectorizer().fit_transform(a).toarray()
print("\nkemiripan kosinus                                          hitungan kata  embedding")
for i, j in ((0, 1), (0, 2)): print(f"{a[i]} / {a[j]:<27} {t[i] @ t[j]:13.2f} {S[i] @ S[j]:10.2f}")
