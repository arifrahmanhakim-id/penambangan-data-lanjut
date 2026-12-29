"""Layanan prediksi: memeriksa masukan, menjawab, dan mencatat setiap permintaan."""
import json, sqlite3, threading, time
from contextlib import asynccontextmanager
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field
from k23_latih import RUMAH

class Mahasiswa(BaseModel):
    """Batas nilai di sini adalah pagar pertama terhadap masukan yang keliru."""
    model_config = ConfigDict(extra="forbid")
    usia_masuk: float = Field(ge=15, le=90)
    nilai_masuk: float = Field(ge=0, le=200)
    ambil_1: int = Field(ge=0, le=30)
    lulus_1: int = Field(ge=0, le=30)
    nilai_1: float = Field(ge=0, le=20)
    ambil_2: int = Field(ge=0, le=30)
    lulus_2: int = Field(ge=0, le=30)
    nilai_2: float = Field(ge=0, le=20)
    biaya_lunas: int = Field(ge=0, le=1)
    beasiswa: int = Field(ge=0, le=1)

keadaan, kunci = {}, threading.Lock()
@asynccontextmanager
async def siap(app):
    keadaan["kartu"] = json.loads((RUMAH / "aktif.json").read_text(encoding="utf-8")); keadaan["model"] = joblib.load(RUMAH / keadaan["kartu"]["berkas"])
    c = keadaan["log"] = sqlite3.connect(RUMAH / "permintaan.db", check_same_thread=False)
    c.execute("pragma journal_mode=wal"); c.execute("pragma synchronous=normal")    # tidak menunggu disk pada setiap catatan
    c.execute("create table if not exists permintaan (waktu real, versi text, masukan text, peluang real, ms real)")
    yield
    c.close()
app = FastAPI(title="Peringatan dini putus kuliah", lifespan=siap)

@app.post("/ramal")
def ramal(m: Mahasiswa):
    """Peluang berhenti, keputusan menurut ambang, dan versi model yang menjawab."""
    t = time.perf_counter(); k = keadaan["kartu"]; isi = m.model_dump()
    p = float(keadaan["model"].predict_proba(pd.DataFrame([isi])[k["kolom"]].astype(float))[0, 1])
    with kunci, keadaan["log"] as c:
        c.execute("insert into permintaan values (?, ?, ?, ?, ?)", (time.time(), k["versi"], json.dumps(isi), p, (time.perf_counter() - t) * 1000))
    return {"peluang": round(p, 4), "perlu_ditinjau": p >= k["ambang"], "versi": k["versi"]}

@app.get("/sehat")
def sehat():
    return {"siap": "model" in keadaan, "versi": keadaan["kartu"]["versi"]}
