"""Aşama 1: ESC-50'yi doğrular, 16 kHz'e çevirir ve parça istatistiklerini çıkarır.

Purpose: makes the data step reproducible and auditable before any training.
  1. Extracts the ESC-50 archive downloaded at a fixed commit.
  2. Checks meta/esc50.csv against the official layout (2000 clips, 400 per
     fold, 40 per class, 8 per fold and class) and every WAV header
     (44.1 kHz, mono, 16-bit, 5 s); checks file names against the metadata.
  3. Records a SHA-256 per file and finds source recordings (src_file) whose
     clips fall in more than one fold.
  4. Resamples every clip to deney/ayarlar.toml [ses] ornekleme_hz with a
     polyphase filter (scipy.signal.resample_poly) and stores float32 without
     clipping: 547 source clips already reach int16 full scale and the filter
     overshoots it slightly, so writing int16 would add new clipping.
  5. Splits each 16 kHz clip into the windows defined in [pencere] and reports
     their RMS level distribution (input for the silent-window decision K-12).
     A window is "digital silence" when every sample is below 0.5 LSB.
Outputs: data/esc50_16k_float32.npy (2000 x samples, manifest order; not in
git), deney/veri_dogrulama.json and deney/esc50_manifest.csv (in git).

Usage (repository root, project venv):
    .\\.venv\\Scripts\\python.exe egitim\\veri_hazirla.py data\\ESC-50-<commit>.zip
On another computer use kurulum.ps1 (or egitim/veri_kur.py), which calls this
script with --rapor-yazma so the tracked reports in deney/ stay unchanged.
"""
import argparse
import collections
import csv
import datetime
import hashlib
import json
import pathlib
import platform
import re
import sys
import wave
import zipfile

import numpy as np
import scipy
from scipy.signal import resample_poly

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ayarlar  # noqa: E402

KOK = pathlib.Path(__file__).resolve().parents[1]
DOSYA_ADI = re.compile(r"^(\d)-(\w+)-([A-Z])-(\d+)\.wav$")
SEVIYE_ESIKLERI_DBFS = (-40, -50, -60, -70, -80)


def wav_oku(yol):
    with wave.open(str(yol), "rb") as w:
        bilgi = (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes())
        veri = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return bilgi, veri


def ac(zip_yolu, hedef_kok):
    with zipfile.ZipFile(zip_yolu) as z:
        ust = z.namelist()[0].split("/")[0]
        hedef = hedef_kok / ust
        if not (hedef / "meta" / "esc50.csv").exists():
            z.extractall(hedef_kok)
    return hedef


def dbfs(rms):
    return 20.0 * np.log10(np.maximum(rms, 1e-12) / 32768.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("zip_yolu", type=pathlib.Path)
    parser.add_argument("--rapor-yazma", action="store_true",
                        help="deney/ altındaki rapor ve dosya listesini güncelleme "
                             "(başka bilgisayarda yeniden üretirken kullanılır)")
    args = parser.parse_args()

    ayar = ayarlar.yukle()
    veri_ayar, pen = ayar["veri"], ayar["pencere"]
    hedef_hiz = ayar["ses"]["ornekleme_hz"]
    kaynak_hiz = veri_ayar["orijinal_ornekleme_hz"]
    klip_ornek = int(round(veri_ayar["klip_suresi_s"] * kaynak_hiz))
    oran = np.gcd(hedef_hiz, kaynak_hiz)
    yukari, asagi = hedef_hiz // oran, kaynak_hiz // oran
    pencere = int(round(pen["uzunluk_s"] * hedef_hiz))
    kaydirma = int(round(pen["egitim_kaydirma_s"] * hedef_hiz))
    sessiz_esik = ayar["sessiz_eleme"]["esik_lsb"]

    commit = re.search(r"([0-9a-f]{40})", args.zip_yolu.name)
    zip_sha = hashlib.sha256(args.zip_yolu.read_bytes()).hexdigest()
    kok = ac(args.zip_yolu, args.zip_yolu.parent)
    cikti = args.zip_yolu.parent / f"esc50_{hedef_hiz // 1000}k_float32.npy"
    hedef_ornek = int(klip_ornek * yukari // asagi)

    with open(kok / "meta" / "esc50.csv", newline="", encoding="utf-8") as f:
        satirlar = list(csv.DictReader(f))

    hatalar = []
    ses_dosyalari = {p.name for p in (kok / "audio").glob("*.wav")}
    meta_dosyalari = {s["filename"] for s in satirlar}
    if len(satirlar) != veri_ayar["klip_sayisi"]:
        hatalar.append(f"meta satır sayısı {len(satirlar)}")
    if ses_dosyalari != meta_dosyalari:
        hatalar.append(f"meta/ses dosyası farkı: {len(ses_dosyalari ^ meta_dosyalari)}")

    fold_say = collections.Counter(int(s["fold"]) for s in satirlar)
    sinif_say = collections.Counter(int(s["target"]) for s in satirlar)
    fold_sinif_say = collections.Counter((int(s["fold"]), int(s["target"])) for s in satirlar)
    sinif_adi = collections.defaultdict(set)
    for s in satirlar:
        sinif_adi[int(s["target"])].add(s["category"])
    beklenen_fold = veri_ayar["klip_sayisi"] // veri_ayar["fold_sayisi"]
    beklenen_sinif = veri_ayar["klip_sayisi"] // veri_ayar["sinif_sayisi"]
    if set(fold_say.values()) != {beklenen_fold} or len(fold_say) != veri_ayar["fold_sayisi"]:
        hatalar.append(f"fold sayımları {dict(fold_say)}")
    if set(sinif_say.values()) != {beklenen_sinif} or len(sinif_say) != veri_ayar["sinif_sayisi"]:
        hatalar.append("sınıf sayımları beklenenden farklı")
    if set(fold_sinif_say.values()) != {beklenen_sinif // veri_ayar["fold_sayisi"]}:
        hatalar.append("fold x sınıf sayımları dengesiz")
    if any(len(v) != 1 for v in sinif_adi.values()):
        hatalar.append("target ile category birebir eşleşmiyor")

    kaynak_fold = collections.defaultdict(set)
    kaynak_sinif = collections.defaultdict(set)
    manifest, seviyeler, sifir_oranlari, tasmalar_db = [], [], [], []
    tamamen_sessiz_parca = 0
    tam_olcek_kaynak = 0
    sinif_parca_seviye = collections.defaultdict(list)
    sirali = sorted(satirlar, key=lambda r: r["filename"])
    tum = np.zeros((len(sirali), hedef_ornek), dtype=np.float32)

    for sira, s in enumerate(sirali, 1):
        ad = s["filename"]
        m = DOSYA_ADI.match(ad)
        if not m or (int(m.group(1)), m.group(2), m.group(3), int(m.group(4))) != (
                int(s["fold"]), s["src_file"], s["take"], int(s["target"])):
            hatalar.append(f"dosya adı meta ile uyuşmuyor: {ad}")
        kaynak_fold[s["src_file"]].add(int(s["fold"]))
        kaynak_sinif[s["src_file"]].add(s["category"])

        yol = kok / "audio" / ad
        bilgi, x = wav_oku(yol)
        if bilgi != (1, 2, kaynak_hiz, klip_ornek):
            hatalar.append(f"{ad} biçimi {bilgi}")
        sifir_oranlari.append(float(np.mean(x == 0)))
        if np.max(np.abs(x.astype(np.int32))) >= 32767:
            tam_olcek_kaynak += 1

        y = resample_poly(x.astype(np.float64), yukari, asagi).astype(np.float32)
        tepe = float(np.max(np.abs(y)))
        if tepe > 32767:
            tasmalar_db.append(20.0 * np.log10(tepe / 32767.0))
        tum[sira - 1] = y

        for bas in range(0, len(y) - pencere + 1, kaydirma):
            parca = y[bas:bas + pencere].astype(np.float64)
            if np.max(np.abs(parca)) < sessiz_esik:
                tamamen_sessiz_parca += 1
            seviye = float(dbfs(np.sqrt(np.mean(parca ** 2))))
            seviyeler.append(seviye)
            sinif_parca_seviye[s["category"]].append(seviye)

        manifest.append({
            "index": sira - 1, "filename": ad, "fold": s["fold"], "target": s["target"],
            "category": s["category"], "src_file": s["src_file"], "take": s["take"],
            "sha256_44k": hashlib.sha256(yol.read_bytes()).hexdigest(),
            "sha256_16k_float32": hashlib.sha256(y.tobytes()).hexdigest(),
        })
        if sira % 250 == 0:
            print(f"  {sira}/{len(satirlar)} klip işlendi", flush=True)

    capraz = {k: sorted(v) for k, v in kaynak_fold.items() if len(v) > 1}
    np.save(cikti, tum)
    seviyeler = np.array(seviyeler)
    parca_sayisi = len(seviyeler)
    rapor = {
        "tarih": datetime.date.today().isoformat(),
        "kaynak": {
            "depo": "https://github.com/karolpiczak/ESC-50",
            "commit": commit.group(1) if commit else None,
            "zip_dosyasi": args.zip_yolu.name,
            "zip_sha256": zip_sha,
        },
        "yazilim": {"python": platform.python_version(), "numpy": np.__version__,
                    "scipy": scipy.__version__},
        "yeniden_ornekleme": {
            "yontem": "scipy.signal.resample_poly (çok fazlı, varsayılan Kaiser pencereli FIR)",
            "kaynak_hz": kaynak_hiz, "hedef_hz": hedef_hiz, "yukari": int(yukari),
            "asagi": int(asagi), "saklama": "float32, int16 ölçeğinde, kırpma yok",
            "cikti": cikti.name, "sekil": [len(sirali), hedef_ornek],
            "kaynakta_tam_olcege_ulasan_klip": tam_olcek_kaynak,
            "int16_sinirini_asan_klip": len(tasmalar_db),
            "tasma_db_medyan": round(float(np.median(tasmalar_db)), 2) if tasmalar_db else 0.0,
            "tasma_db_en_buyuk": round(float(np.max(tasmalar_db)), 2) if tasmalar_db else 0.0,
        },
        "dogrulama": {
            "hatalar": hatalar,
            "gecti": not hatalar,
            "klip": len(satirlar),
            "fold_basina": dict(sorted(fold_say.items())),
            "sinif_sayisi": len(sinif_say),
            "sinif_basina_klip": sorted(set(sinif_say.values())),
            "fold_sinif_basina_klip": sorted(set(fold_sinif_say.values())),
        },
        "kaynak_kayitlar": {
            "toplam": len(kaynak_fold),
            "birden_fazla_folda": len(capraz),
            "bu_kayitlardaki_klip": sum(1 for s in satirlar if s["src_file"] in capraz),
            "ayrinti": {k: {"foldlar": v, "siniflar": sorted(kaynak_sinif[k])}
                        for k, v in sorted(capraz.items())},
        },
        "dijital_sessizlik": {
            "tamamen_sifir_ornek_orani_ortalama": round(float(np.mean(sifir_oranlari)), 4),
            "en_az_yarisi_sifir_olan_klip": int(sum(o >= 0.5 for o in sifir_oranlari)),
        },
        "parcalar": {
            "pencere_s": pen["uzunluk_s"], "kaydirma_s": pen["egitim_kaydirma_s"],
            "klip_basina": parca_sayisi // len(satirlar),
            "toplam": parca_sayisi,
            "dijital_sessiz": tamamen_sessiz_parca,
            "rms_dbfs_yuzdelik": {str(p): round(float(np.percentile(seviyeler, p)), 1)
                                  for p in (1, 5, 10, 25, 50)},
            "esik_altinda": {str(e): int(np.sum(seviyeler < e)) for e in SEVIYE_ESIKLERI_DBFS},
            "esik_altinda_en_cok_sinif_-60": sorted(
                ((c, int(np.sum(np.array(v) < -60))) for c, v in sinif_parca_seviye.items()),
                key=lambda t: -t[1])[:8],
        },
    }

    deney = KOK / "deney"
    if not args.rapor_yazma:
        (deney / "veri_dogrulama.json").write_text(
            json.dumps(rapor, ensure_ascii=False, indent=2), encoding="utf-8")
        with open(deney / "esc50_manifest.csv", "w", newline="", encoding="utf-8") as f:
            yazici = csv.DictWriter(f, fieldnames=list(manifest[0]))
            yazici.writeheader()
            yazici.writerows(manifest)

    print(json.dumps({k: rapor[k] for k in ("kaynak", "dogrulama")}, ensure_ascii=False, indent=2))
    print(f"Farklı fold'lara dağılmış kaynak kayıt: {len(capraz)} / {len(kaynak_fold)}")
    print(f"Parça: {parca_sayisi}, dijital sessiz: {tamamen_sessiz_parca}, "
          f"eşik altı: {rapor['parcalar']['esik_altinda']}")
    print("Yeniden örnekleme:", json.dumps(rapor["yeniden_ornekleme"], ensure_ascii=False))
    if hatalar:
        sys.exit("DOĞRULAMA BAŞARISIZ")


if __name__ == "__main__":
    main()
