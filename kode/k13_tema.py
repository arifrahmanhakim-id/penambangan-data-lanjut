"""Menemukan tema dari klaster embedding, lalu memberi nama dengan kata yang khas."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import polars as pl
from bahasa import vektor
from data_ulasan import muat

d = pl.concat([muat(b) for b in ("train", "valid", "test")])
teks = d["text"].to_list()
E = vektor(teks); E = E - E.mean(0); E /= np.linalg.norm(E, axis=1, keepdims=True)
HENTI = set("yang dan di ke dari ini itu untuk dengan ada tidak juga saya kami kita anda nya pada sangat bisa akan dalam sudah atau karena jadi lebih saat ya kalau tapi buat seperti oleh dapat adalah banyak lagi hanya aku dia mau sama para sini hari tahun satu serta telah masih bagi sekali cukup orang secara namun secara agar tetapi lain apa belum bukan mereka sebagai harus semua begitu sampai kamu".split())
hitung = CountVectorizer(token_pattern=r"[a-zA-Z]{3,}", min_df=5, stop_words=sorted(HENTI)); C = hitung.fit_transform(teks).toarray(); kata = hitung.get_feature_names_out()
def khas(k, banyak=6):
    """Bobot kata per klaster: sering di dalam klaster, jarang di klaster lain."""
    T = np.array([C[k == j].sum(0) for j in np.unique(k)]); W = T / np.maximum(T.sum(1, keepdims=True), 1) * np.log(1 + T.sum() / len(T) / np.maximum(T.sum(0), 1))
    return [np.argsort(-w)[:banyak] for w in W]
ada = C > 0; N = len(teks)
def npmi(kelompok):
    """Seberapa sering kata teratas muncul bersama dalam teks yang sama."""
    r = []
    for t in kelompok:
        for a in range(len(t)):
            for b in range(a):
                p = (ada[:, t[a]] & ada[:, t[b]]).mean(); r.append(-1 if p == 0 else np.log(p / ada[:, t[a]].mean() / ada[:, t[b]].mean()) / -np.log(p) if p < 1 else 1)
    return np.mean(r)
T = TfidfVectorizer(min_df=5, sublinear_tf=True, stop_words=sorted(HENTI)).fit_transform(teks).toarray()
print(f"teks {N}\n\nbahan klaster     banyak tema  keterpaduan kata  kestabilan")
for nama, X in (("hitungan kata", T), ("embedding", E)):
    for m in (6, 10):
        K = [KMeans(m, n_init=5, random_state=s).fit_predict(X) for s in range(5)]
        print(f"{nama:<17} {m:11d} {np.mean([npmi(khas(k)) for k in K]):17.3f} {np.mean([adjusted_rand_score(K[a], K[b]) for a in range(5) for b in range(a)]):11.3f}")
k = KMeans(6, n_init=20, random_state=7).fit_predict(E); y = d["label"].to_numpy()
print("\ntema  teks  positif  negatif  kata khas")
for j, t in enumerate(khas(k)):
    m = k == j; print(f"{j + 1:<4} {m.sum():5d} {(y[m] == 'positive').mean():8.2f} {(y[m] == 'negative').mean():8.2f}  {', '.join(kata[t])}")
