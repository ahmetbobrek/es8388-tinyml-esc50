"""Checks the ignored data/ folder and restores it on any computer.

Purpose: data/ is not in git, so a fresh clone (e.g. at home) has no dataset.
This script makes data/ identical on every computer, using only values that
are tracked in git (deney/ayarlar.toml [veri], deney/esc50_manifest.csv):
  1. Original ESC-50 files: every audio file and meta/esc50.csv is checked by
     SHA-256. If anything is missing or different, the archive of the pinned
     commit is downloaded (if not present) and extracted again.
     The zip's own SHA-256 is only a warning: GitHub builds archives on demand,
     so the zip bytes may change while the files inside stay identical.
  2. 16 kHz float32 data: if missing, veri_hazirla.py rebuilds it (without
     touching the tracked reports); each clip is then compared with the
     recorded SHA-256. A mismatch is reported as a warning, because different
     NumPy/SciPy builds can change the last floating-point bits.
Run: kurulum.ps1 (Windows) or  <venv python> egitim/veri_kur.py [--zorla]
"""
import argparse
import csv
import hashlib
import pathlib
import shutil
import subprocess
import sys
import urllib.request
import zipfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ayarlar  # noqa: E402

KOK = pathlib.Path(__file__).resolve().parents[1]
DATA = KOK / "data"
MANIFEST = KOK / "deney" / "esc50_manifest.csv"


def sha256(yol, blok=1 << 20):
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for parca in iter(lambda: f.read(blok), b""):
            h.update(parca)
    return h.hexdigest()


def indir(url, hedef):
    gecici = hedef.with_suffix(hedef.suffix + ".part")
    print(f"İndiriliyor: {url}")
    with urllib.request.urlopen(url) as yanit, open(gecici, "wb") as f:
        toplam = 0
        for parca in iter(lambda: yanit.read(1 << 20), b""):
            f.write(parca)
            toplam += len(parca)
            if toplam % (50 << 20) < (1 << 20):
                print(f"  {toplam >> 20} MB", flush=True)
    gecici.replace(hedef)


def orijinaller_tamam(klasor, manifest, meta_sha):
    meta = klasor / "meta" / "esc50.csv"
    if not meta.exists() or sha256(meta) != meta_sha:
        return False, "meta/esc50.csv eksik veya farklı"
    hatali = [s["filename"] for s in manifest
              if not (klasor / "audio" / s["filename"]).exists()
              or sha256(klasor / "audio" / s["filename"]) != s["sha256_44k"]]
    if hatali:
        return False, f"{len(hatali)} ses dosyası eksik veya farklı (ör. {hatali[0]})"
    return True, f"{len(manifest)} ses dosyası ve meta/esc50.csv doğrulandı"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--zorla", action="store_true",
                        help="mevcut dosyalara bakmadan her şeyi yeniden indir ve üret")
    args = parser.parse_args()

    veri = ayarlar.yukle()["veri"]
    commit = veri["kaynak_commit"]
    zip_yolu = DATA / f"ESC-50-{commit}.zip"
    klasor = DATA / f"ESC-50-{commit}"
    npy = DATA / f"esc50_{ayarlar.yukle()['ses']['ornekleme_hz'] // 1000}k_float32.npy"
    with open(MANIFEST, newline="", encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))
    DATA.mkdir(exist_ok=True)

    if args.zorla:
        for yol in (zip_yolu, npy):
            yol.unlink(missing_ok=True)
        shutil.rmtree(klasor, ignore_errors=True)

    # 1. Original files
    tamam, mesaj = orijinaller_tamam(klasor, manifest, veri["meta_csv_sha256"])
    print(f"[1/2] Orijinal ESC-50: {mesaj}")
    if not tamam:
        if not zip_yolu.exists():
            indir(f"{veri['kaynak_depo']}/archive/{commit}.zip", zip_yolu)
        if sha256(zip_yolu) != veri["kaynak_zip_sha256"]:
            print("  UYARI: zip özeti kayıtlı değerden farklı; içerik dosya dosya kontrol edilecek.")
        shutil.rmtree(klasor, ignore_errors=True)
        with zipfile.ZipFile(zip_yolu) as z:
            z.extractall(DATA)
        tamam, mesaj = orijinaller_tamam(klasor, manifest, veri["meta_csv_sha256"])
        print(f"  Açıldıktan sonra: {mesaj}")
        if not tamam:
            sys.exit("HATA: indirilen veri kayıtlı içerikle uyuşmuyor; yeniden üretim güvenilir değil.")
        npy.unlink(missing_ok=True)  # derived data must be rebuilt from the restored originals

    # 2. 16 kHz data
    if not npy.exists():
        print(f"[2/2] {npy.name} yok; yeniden üretiliyor (birkaç dakika sürer)...")
        if not zip_yolu.exists():
            indir(f"{veri['kaynak_depo']}/archive/{commit}.zip", zip_yolu)
        subprocess.run([sys.executable, str(KOK / "egitim" / "veri_hazirla.py"),
                        str(zip_yolu), "--rapor-yazma"], check=True)
    dizi = np.load(npy, mmap_mode="r")
    if dizi.shape[0] != len(manifest):
        sys.exit(f"HATA: {npy.name} şekli {dizi.shape}, beklenen {len(manifest)} satır")
    farkli = [s["filename"] for s in manifest
              if hashlib.sha256(np.ascontiguousarray(dizi[int(s["index"])]).tobytes()).hexdigest()
              != s["sha256_16k_float32"]]
    if farkli:
        print(f"[2/2] UYARI: {len(farkli)} klibin 16 kHz özeti kayıtlı değerden farklı "
              f"(ör. {farkli[0]}). Muhtemel neden farklı NumPy/SciPy derlemesi; "
              f"egitim/requirements.txt sürümlerini kontrol edin.")
    else:
        print(f"[2/2] 16 kHz veri: {dizi.shape[0]} klibin tamamı kayıtlı özetlerle aynı.")
    print("Veri hazır:", DATA)


if __name__ == "__main__":
    main()
