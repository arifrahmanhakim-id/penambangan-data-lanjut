"""Vektor untuk kata yang tidak pernah dilihat, disusun dari potongan hurufnya."""
import numpy as np
from gensim.models import FastText
from korpus import FOLDER
f = FastText.load(str(FOLDER / "potongan.model")).wv
print("kata yang tidak ada di kosakata   tiga kata terdekat menurut potongan huruf")
for w in ("makanannya", "nyamannya", "pelayanannya", "bandungnya", "mantaaap", "gratisan", "murahan", "recommended"): print(f"{w:<18} {'ada' if w in f.key_to_index else 'tidak ada':<12} {', '.join(k for k, _ in f.most_similar(w, topn=3, restrict_vocab=30000))}")
