"""Memecah Undang-Undang Nomor 27 Tahun 2022 menjadi satu potongan per pasal."""
import re
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[1] / "data" / "unduhan" / "uupdp"

def muat():
    """Daftar (pasal, teks) dari batang tubuh, tanpa kepala halaman dan penggalan."""
    baris = (FOLDER / "uu27.txt").read_text(encoding="utf-8").splitlines()
    baris = [b.strip() for b in baris]
    buang = re.compile(r"^(.*UBLIK INDONES.*|PRES.DEN|SK No.*|[FP]RE?SI?DEN|REPUB\S* INDONES\S*|[-\d\s]+-+|.*\.\s?\.\s?\.|BAB [IVXL]+|)$", re.I)
    pasal, isi = None, {}
    for b in baris:
        m = re.fullmatch(r"Pasa[l7J]?\s?(\S{1,2})", b)                          # pindaian sering salah membaca angka
        nomor = m and m[1].translate(str.maketrans("IlOTJ", "11077"))
        if b == "Pasa722":
            nomor = "22"
        if nomor and nomor.isdigit() and int(nomor) == (pasal or 0) + 1:
            pasal = int(nomor); isi[pasal] = []
        elif b.upper().startswith("PENJELASAN") and pasal and pasal > 70:
            break
        elif pasal and not buang.match(b) and not (b.isupper() and len(b) > 3):
            isi[pasal].append(b)
    isi = {p: re.sub(r"(\w)- (\w)", r"\1\2", " ".join(x)) for p, x in isi.items()}
    isi[76] = isi[76].split("Agar")[0].strip() + " diundangkan."                 # sesudahnya hanya pengesahan dan penjelasan
    return isi

if __name__ == "__main__":
    for p, t in muat().items():
        print(f"Pasal {p}: {t}")
