"""Aşama 5 otomasyonu: adayları eğitmeden kartta ölçer (RAM, Flash, gecikme).

Her aday için sırayla:
  1. Rastgele ağırlıklı INT8 modeli üretir (egitim/rastgele_model.py ile aynı kod yolu).
  2. firmware/esp32_a1s_tflm_bench'i derler ve karta yazar (run.ps1 flash).
  3. Seri porttan BENCH satırlarını okur (arena baytı, Invoke süreleri).
  4. deney/ayarlar.toml'daki K-1 kuralına göre yerleşimi seçer ve sonucu
     deney/onelme/sonuclar.csv dosyasına ekler. Ham satırlar
     firmware/esp32_a1s_tflm_bench/logs/ içine yazılır.

Aday uzayı: ayarlar.toml [izgara]: 8 öznitelik x model_derinlik x model_genislik (96).
Kesilirse kaldığı yerden sürer: sonuclar.csv'de olan adaylar atlanır.

Kullanım (kök klasörden, kart bağlı):
    .\\.venv\\Scripts\\python.exe egitim\\onelme_olc.py --dogrula      # bilinen adayı yeniden ölç
    .\\.venv\\Scripts\\python.exe egitim\\onelme_olc.py --sinir 3        # ilk 3 aday
    .\\.venv\\Scripts\\python.exe egitim\\onelme_olc.py                  # hepsi (saatler sürer)
    .\\.venv\\Scripts\\python.exe egitim\\onelme_olc.py --liste          # kartsız: aday listesi ve tahmini süre
Seçenekler: --port COM8, --aday <alt metin süzgeci>.

Bu betik GECİKMENİN yalnızca model (Invoke) kısmını ölçer. Öznitelik çıkarma süresi
ayrıca ölçülür; bütçeye (500 ms) ikisinin toplamı karşılaştırılır.
"""
import argparse
import csv
import datetime
import itertools
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

KOK = pathlib.Path(__file__).resolve().parents[1]
BENCH = KOK / "firmware" / "esp32_a1s_tflm_bench"
SONUC = KOK / "deney" / "onelme" / "sonuclar.csv"
LOGLAR = BENCH / "logs"
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ayarlar  # noqa: E402

# Test 2 (README, Experiment 5): bilinen adayın daha önce ölçülmüş değerleri.
DOGRULAMA_ADAYI = ("logmel", 40, 20, 3, 32)
DOGRULAMA_REF_US = {"psram": 216800, "internal": 20100}
DOGRULAMA_TOLERANS = 0.05

ALANLAR = [
    "aday", "oznitelik", "bant", "kaydirma_ms", "derinlik", "genislik", "giris_sekli",
    "dagitim_parametre", "keras_parametre", "tflite_bayt", "uygulama_bayt",
    "arena_bayt", "psram_tekrar", "psram_ortanca_us", "psram_p95_us", "psram_max_us",
    "dahili_arena_bayt", "dahili_tekrar", "dahili_ortanca_us", "dahili_p95_us", "dahili_max_us",
    "dahili_sigmadi", "kural_yeri", "invoke_ortanca_ms", "uyari_sayisi", "hata", "cpu_mhz_olculen",
    "tensorflow", "tarih",
]


def mac_tahmini(sekil, derinlik, genislik):
    """DS-CNN çarpma-toplama sayısı (egitim/modeller.py yapısı); yalnızca sıralama ve süre tahmini için."""
    h, w = -(-sekil[0] // 2), -(-sekil[1] // 2)
    blok = h * w * genislik * 9 + h * w * genislik * genislik
    return h * w * genislik * 9 + derinlik * blok + genislik * 10


def adaylari_listele(ayar):
    iz = ayar["izgara"]
    liste = []
    for oz in ayarlar.adaylar(ayar):
        sekil = ayarlar.aday_degerleri(ayar, oz)["giris_sekli"]
        for d, g in itertools.product(iz["model_derinlik"], iz["model_genislik"]):
            liste.append({"oz": oz, "derinlik": d, "genislik": g, "sekil": sekil,
                          "kimlik": f"{oz.kimlik}_d{d}_w{g}", "mac": mac_tahmini(sekil, d, g)})
    return sorted(liste, key=lambda a: (a["mac"], a["kimlik"]))  # küçükten büyüğe


def yapilanlar():
    if not SONUC.exists():
        return set()
    with open(SONUC, encoding="utf-8", newline="") as f:
        return {s["aday"] for s in csv.DictReader(f) if not s["hata"]}


def model_uret(a, ayar):
    import numpy as np  # noqa: F401
    import tensorflow as tf
    import modeller
    import rastgele_model as rm
    tf.keras.utils.set_random_seed(0)
    model = modeller.ds_cnn(a["sekil"], ayar["veri"]["sinif_sayisi"], a["derinlik"], a["genislik"])
    rm.sinyal_koruyan_agirliklar(model, a["sekil"], 0)
    tflite = rm.int8_tflite(model, a["sekil"], 0)
    carpan = rm.softmax_carpani(tflite)
    if carpan <= 1.0:  # kartta TFLM Softmax hazırlığında abort eder; kartı yazmadan dur
        raise RuntimeError(f"Softmax çarpanı {carpan:.3g} <= 1, model kartta çalışmaz")
    rm.CIKTI_CC.write_text(rm.c_dizisi(tflite, a["kimlik"]), encoding="utf-8")
    bilgi = {"aday": a["kimlik"], "giris_sekli": list(a["sekil"]), "derinlik": a["derinlik"],
             "genislik": a["genislik"], "keras_parametre": int(model.count_params()),
             "dagitim_parametre": modeller.dagitim_parametre_sayisi(model),
             "tflite_bayt": len(tflite), "tohum": 0, "tensorflow": tf.__version__}
    hedef = KOK / "deney" / "onelme"
    hedef.mkdir(parents=True, exist_ok=True)
    (hedef / f"{a['kimlik']}.json").write_text(json.dumps(bilgi, indent=2), encoding="utf-8")
    return bilgi


def derle_ve_yaz(port):
    # Tuzak (oturum notu): sdkconfig.defaults değişince eski sdkconfig yenilenmez.
    cfg = BENCH / "sdkconfig"
    if cfg.exists() and "CONFIG_ESP_TASK_WDT_CHECK_IDLE_TASK_CPU0 is not set" not in cfg.read_text(encoding="utf-8"):
        cfg.unlink()
        print("  eski sdkconfig silindi (sdkconfig.defaults değişmişti)")
    kabuk = shutil.which("pwsh") or shutil.which("powershell")
    komut = [kabuk, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(BENCH / "run.ps1"), "flash", "-Port", port]
    sonuc = subprocess.run(komut, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if sonuc.returncode != 0:
        raise RuntimeError("derleme/yazma başarısız:\n" + (sonuc.stdout + sonuc.stderr)[-1500:])
    bin_yolu = BENCH / "build" / "esp32_a1s_tflm_bench.bin"
    return bin_yolu.stat().st_size if bin_yolu.exists() else None


class OlcumHatasi(RuntimeError):
    """Seri okuma başarısız; o ana kadar alınan satırlar .satirlar içindedir (kayda geçirilir)."""

    def __init__(self, mesaj, satirlar):
        super().__init__(mesaj)
        self.satirlar = satirlar


def seri_oku(port, zaman_asimi_s):
    import serial
    satirlar = []
    with serial.Serial(port, 115200, timeout=0.25) as p:
        p.dtr = False
        p.rts = True
        time.sleep(0.2)
        p.rts = False  # kartı sıfırla
        basladi = False
        bitis = time.time() + zaman_asimi_s
        while time.time() < bitis:
            ham = p.readline()
            if not ham:
                continue
            satir = ham.decode("ascii", errors="replace").strip()
            if satir.startswith("BENCH_START"):
                basladi = True
            if basladi and (satir.startswith("abort()") or "Guru Meditation" in satir):
                raise OlcumHatasi("kart çöktü: " + " | ".join(satirlar[-4:] + [satir[:120]]), satirlar + ["CRASH," + satir[:200]])
            if basladi and satir.split(",")[0] in ("INFO", "BENCH", "ERROR", "CSV_HEADER"):
                satirlar.append(satir)
            elif basladi and (satir.startswith("E (") or "task_wdt" in satir):
                satirlar.append("WARN," + satir.replace(",", ";"))
            if satir == "BENCH_DONE":
                return satirlar
    raise OlcumHatasi(f"BENCH_DONE gelmedi ({len(satirlar)} satır alındı)", satirlar)


def ayristir(satirlar, esik_bayt):
    # ERROR,arena_alloc,internal: arena dahili RAM'e sığmıyor (en büyük blok ~172 KB). Bu bir ölçüm
    # hatası değil, K-1 kuralının beklenen sonucudur (PSRAM'e gidilir); hata sayılmaz.
    sonuc = {"uyari": sum(s.startswith("WARN,") for s in satirlar),
             "hatalar": [s for s in satirlar if s.startswith("ERROR,") and not s.startswith("ERROR,arena_alloc,internal")],
             "dahili_sigmadi": any(s.startswith("ERROR,arena_alloc,internal") for s in satirlar), "yer": {}, "info": {}}
    for s in satirlar:
        p = s.split(",")
        if p[0] == "INFO":
            sonuc["info"][p[1]] = p[2] if len(p) > 2 else ""
        elif p[0] == "BENCH":
            _, _, _, yer, arena, tekrar, med, p95, mn, mx = p
            sonuc["yer"][yer] = {"arena": int(arena), "tekrar": int(tekrar), "ort": int(med),
                                 "p95": int(p95), "min": int(mn), "max": int(mx)}
    return sonuc


def satir_olustur(a, bilgi, uygulama_bayt, s, esik_bayt):
    ps, ic = s["yer"].get("psram"), s["yer"].get("internal")
    # K-1: arena + 1 KiB eşik içindeyse dahili RAM, değilse PSRAM.
    if ps and (ps["arena"] + 1024) <= esik_bayt and ic:
        kural, secilen = "dahili", ic
    elif ps:
        kural, secilen = "psram", ps
    else:
        kural, secilen = "", None
    return {
        "aday": a["kimlik"], "oznitelik": a["oz"].oznitelik_turu, "bant": a["oz"].mel_bant,
        "kaydirma_ms": a["oz"].cerceve_kaydirma_ms, "derinlik": a["derinlik"], "genislik": a["genislik"],
        "giris_sekli": "x".join(str(v) for v in a["sekil"]),
        "dagitim_parametre": bilgi["dagitim_parametre"], "keras_parametre": bilgi["keras_parametre"],
        "tflite_bayt": bilgi["tflite_bayt"], "uygulama_bayt": uygulama_bayt or "",
        "arena_bayt": ps["arena"] if ps else "", "psram_tekrar": ps["tekrar"] if ps else "",
        "psram_ortanca_us": ps["ort"] if ps else "", "psram_p95_us": ps["p95"] if ps else "",
        "psram_max_us": ps["max"] if ps else "",
        "dahili_arena_bayt": ic["arena"] if ic else "", "dahili_tekrar": ic["tekrar"] if ic else "",
        "dahili_ortanca_us": ic["ort"] if ic else "", "dahili_p95_us": ic["p95"] if ic else "",
        "dahili_max_us": ic["max"] if ic else "",
        "dahili_sigmadi": int(s["dahili_sigmadi"]), "kural_yeri": kural, "invoke_ortanca_ms": f"{secilen['ort'] / 1000:.3f}" if secilen else "",
        "uyari_sayisi": s["uyari"], "hata": ";".join(h.replace(",", ":") for h in s["hatalar"]) or ("psram_yok" if not ps else ""),
        "cpu_mhz_olculen": s["info"].get("cpu_mhz_measured", ""), "tensorflow": bilgi["tensorflow"],
        "tarih": datetime.datetime.now().isoformat(timespec="seconds"),
    }


def sonuc_ekle(satir):
    SONUC.parent.mkdir(parents=True, exist_ok=True)
    yeni = not SONUC.exists()
    with open(SONUC, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ALANLAR, extrasaction="ignore")
        if yeni:
            w.writeheader()
        w.writerow(satir)


def tek_aday(a, ayar, port):
    print(f"\n== {a['kimlik']}  giriş {a['sekil']}  (~{a['mac'] / 1e6:.1f} M işlem)")
    t0 = time.time()
    bilgi = model_uret(a, ayar)
    print(f"  model: {bilgi['dagitim_parametre']} parametre, {bilgi['tflite_bayt']} B  ({time.time() - t0:.0f} s)")
    uygulama = derle_ve_yaz(port)
    print(f"  derlendi ve yazıldı, uygulama {uygulama} B  ({time.time() - t0:.0f} s)")
    # En kötü durum: tüm çıkarımlar PSRAM'de ~100 ns/işlem (Test 2) + dahili tekrar + pay.
    tahmin_s = a["mac"] * 100e-9
    zaman_asimi = 90 + 7 * tahmin_s * 2 + 55 * tahmin_s * 0.15
    LOGLAR.mkdir(exist_ok=True)
    try:
        satirlar = seri_oku(port, zaman_asimi)
    except OlcumHatasi as e:
        # Nedeni sonradan incelemek için kısmi satırlar kaydedilir.
        (LOGLAR / f"bench_tflm_{a['kimlik']}_HATA_{datetime.datetime.now():%Y%m%d_%H%M%S}.csv").write_text(
            "\n".join(e.satirlar) + "\n", encoding="utf-8")
        raise
    (LOGLAR / f"bench_tflm_{a['kimlik']}_{datetime.datetime.now():%Y%m%d_%H%M%S}.csv").write_text(
        "\n".join(satirlar) + "\n", encoding="utf-8")
    s = ayristir(satirlar, ayar["butce"]["arena_dahili_esik_bayt"])
    if s["info"].get("model") != a["kimlik"]:
        raise RuntimeError(f"Karttaki model {s['info'].get('model')} beklenen {a['kimlik']} değil")
    satir = satir_olustur(a, bilgi, uygulama, s, ayar["butce"]["arena_dahili_esik_bayt"])
    sonuc_ekle(satir)
    print(f"  arena {satir['arena_bayt']} B | PSRAM {satir['psram_ortanca_us']} us ({satir['psram_tekrar']} tekrar) | "
          f"dahili {satir['dahili_ortanca_us'] or '-'} us | kural: {satir['kural_yeri']} | uyarı {satir['uyari_sayisi']} | "
          f"{time.time() - t0:.0f} s")
    return satir


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", default="COM8")
    ap.add_argument("--aday", default="", help="kimlikte geçen alt metin süzgeci")
    ap.add_argument("--sinir", type=int, default=0, help="en çok bu kadar aday ölç")
    ap.add_argument("--dogrula", action="store_true", help="bilinen adayı (Test 2) ölç ve karşılaştır")
    ap.add_argument("--liste", action="store_true", help="kartsız: adayları ve tahmini süreyi yaz")
    args = ap.parse_args()

    ayar = ayarlar.yukle()
    if ayar.get("acik_kararlar"):
        sys.exit(f"Açık karar var, ölçümden önce kapanmalı: {ayar['acik_kararlar']}")
    tum = adaylari_listele(ayar)

    if args.liste:
        for i, a in enumerate(tum, 1):
            print(f"{i:3d} {a['kimlik']:<28} {a['sekil'][0]}x{a['sekil'][1]:<3} {a['mac'] / 1e6:7.1f} M işlem")
        print(f"Toplam {len(tum)} aday.")
        return

    if args.dogrula:
        tur, bant, ks, d, g = DOGRULAMA_ADAYI
        kimlik = f"{tur}_b{bant}_h{ks}_d{d}_w{g}"
        # Derinlik 3 ızgarada yok (2, 4, 6); doğrulama adayı Test 2'den gelen ayrı bir durumdur.
        oz = ayarlar.Aday(tur, bant, ks)
        sekil = ayarlar.aday_degerleri(ayar, oz)["giris_sekli"]
        a = {"oz": oz, "derinlik": d, "genislik": g, "sekil": sekil, "kimlik": kimlik,
             "mac": mac_tahmini(sekil, d, g)}
        satir = tek_aday(a, ayar, args.port)
        tamam = True
        for yer, ref in DOGRULAMA_REF_US.items():
            olculen = satir["psram_ortanca_us" if yer == "psram" else "dahili_ortanca_us"]
            fark = abs(int(olculen) - ref) / ref if olculen != "" else 1.0
            durum = "GEÇTİ" if fark <= DOGRULAMA_TOLERANS else "KALDI"
            tamam &= fark <= DOGRULAMA_TOLERANS
            print(f"  doğrulama {yer}: ölçülen {olculen} us, Test 2 {ref} us, fark %{100 * fark:.1f}  {durum}")
        sys.exit(0 if tamam else 1)

    bitenler = yapilanlar()
    siradaki = [a for a in tum if a["kimlik"] not in bitenler and args.aday in a["kimlik"]]
    if args.sinir:
        siradaki = siradaki[:args.sinir]
    print(f"Toplam {len(tum)} aday, tamamlanan {len(bitenler)}, bu çalıştırmada {len(siradaki)}")
    ust_uste_hata = 0
    for a in siradaki:
        try:
            tek_aday(a, ayar, args.port)
            ust_uste_hata = 0
        except Exception as e:  # noqa: BLE001
            ust_uste_hata += 1
            print(f"  HATA: {str(e)[:600]}")
            if ust_uste_hata >= 3:
                sys.exit("Üst üste 3 hata, durduruldu (kart/port/ortam sorunu olabilir).")


if __name__ == "__main__":
    main()
