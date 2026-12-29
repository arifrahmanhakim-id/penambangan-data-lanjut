"""Pembungkus tipis untuk model embedding, pemeringkat ulang, dan model bahasa lokal."""
import json
import urllib.request
from functools import lru_cache
import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

@lru_cache
def _muat(nama, jenis):
    return AutoTokenizer.from_pretrained(nama), jenis.from_pretrained(nama).eval()

@torch.no_grad()
def vektor(teks, awalan="query: ", nama="intfloat/multilingual-e5-small", batch=32):
    """Vektor bernorma satu; e5 meminta awalan 'query: ' atau 'passage: '."""
    tok, m = _muat(nama, AutoModel)
    hasil = []
    for i in range(0, len(teks), batch):
        x = tok([awalan + t for t in teks[i:i + batch]], padding=True, truncation=True, max_length=512, return_tensors="pt")
        h, mask = m(**x).last_hidden_state, x["attention_mask"][..., None]
        z = (h * mask).sum(1) / mask.sum(1)
        hasil.append(torch.nn.functional.normalize(z, dim=1).numpy())
    return np.concatenate(hasil)

@torch.no_grad()
def peringkat(tanya, teks, nama="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"):
    """Skor kecocokan sebuah pertanyaan dengan setiap teks."""
    tok, m = _muat(nama, AutoModelForSequenceClassification)
    x = tok([tanya] * len(teks), teks, padding=True, truncation=True, max_length=512, return_tensors="pt")
    return m(**x).logits.reshape(-1).numpy()

ALAMAT = "http://127.0.0.1:8099/v1/chat/completions"      # llama-server yang berjalan di komputer sendiri

def jawab(pesan, panjang=120, skema=None):
    """Jawaban tanpa pengundian; skema JSON, bila diberikan, memaksa bentuk jawabannya."""
    isi = {"messages": [{"role": "user", "content": pesan}], "temperature": 0, "max_tokens": panjang}
    if skema:
        isi["response_format"] = {"type": "json_schema", "json_schema": {"name": "jawaban", "schema": skema}}
    minta = urllib.request.Request(ALAMAT, json.dumps(isi).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(minta, timeout=300))["choices"][0]["message"]["content"].strip()
