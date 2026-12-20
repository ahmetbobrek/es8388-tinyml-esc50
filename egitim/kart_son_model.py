"""Makale 4.7: son yapılandırmanın kartta uçtan uca ölçümü ve bilgisayar–kart eşdeğerliği.

1. Tablolar (firmware/esp32_a1s_son_model/main/e2e_tables.h): Hann penceresi, 32 bantlı HTK Mel tablosu,
   log epsilon, son modelin normalizasyonu (.norm.npz), INT8 giriş ölçeği; N sabit test penceresi
   (int16, 1 s) ve bilgisayarın bu pencereler için ürettiği INT8 giriş ile INT8 çıkış (TFLite yorumlayıcı).
   Pencereler: sabit tohumla seçilen N farklı sınıftan birer sessiz olmayan parça. Ses int16'ya
   yuvarlanır (kart int16 alır); bilgisayar referansı da aynı int16 pencereden egitim/oznitelik.py ile
   hesaplanır. Son model 5 fold'un tamamıyla eğitildiği için bu pencereler eğitim verisidir: amaç başarım
   değil, hattın kartta bilgisayardakiyle aynı kararı vermesidir.
2. Model: deney/ptq_v2/son/son_<aday>_t0_model_data.cc -> firmware main/model_data.cc.
3. --derle: run.ps1 build + size; Flash (uygulama .bin) ve statik bellek deney/kart_v2/'ye yazılır.
4. --port COMx: derle + yaz + seri oku; eşdeğerlik ve süreler deney/kart_v2/son_model_kart.json'a,
   ham log firmware/esp32_a1s_son_model/logs/'a. (pyserial gerekir: pip install pyserial)

Kullanım (kök klasörden, PowerShell'den; Git Bash'ten DEĞİL — ESP-IDF MSys altında derlemez):
    .\\.venv\\Scripts\\python.exe egitim\\kart_son_model.py --sadece-tablo
    .\\.venv\\Scripts\\python.exe egitim\\kart_son_model.py --derle
    .\\.venv\\Scripts\\python.exe egitim\\kart_son_model.py --port COM4
"""
import argparse
import datetime
import json
import pathlib
import re
import shutil
import subprocess
import sys

import numpy as np
from scipy.signal import get_window

KOK = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ayarlar  # noqa: E402
import oznitelik  # noqa: E402

FW = KOK / "firmware" / "esp32_a1s_son_model"
BASLIK = FW / "main" / "e2e_tables.h"
CIKTI = KOK / "deney" / "kart_v2"
N_PENCERE, TOHUM = 16, 0


def dizi(ad, tip, v):
    metin = ",".join(repr(float(x)) + "f" if tip == "float" else str(int(x)) for x in np.ravel(v))
    return f"static const {tip} {ad}[] = {{{metin}}};\n"


def dizi2(ad, tip, m):
    satirlar = ",\n".join("{" + ",".join(str(int(x)) for x in r) + "}" for r in m)
    return f"static const {tip} {ad}[{m.shape[0]}][{m.shape[1]}] = {{\n{satirlar}}};\n"


def hazirla(ayar):
    import tensorflow as tf
    aday = ayar["secim"]["son_model_v2"]
    tur, bant, hop = re.match(r"(logmel|mfcc)_b(\d+)_h(\d+)_", aday).groups()
    bant, hop = int(bant), int(hop)
    assert tur == "logmel", "firmware yalnız log-Mel hattını içerir"
    son = ayarlar.sonuc_dizini(ayar, "ptq") / "son"
    tflite = (son / f"son_{aday}_t0.int8.tflite").read_bytes()
    norm = np.load(ayarlar.sonuc_dizini(ayar, "egitim") / "modeller_son" / f"son_{aday}_t0.norm.npz")
    ort, sap = norm["ortalama"].astype(np.float64), norm["sapma"].astype(np.float64)

    it = tf.lite.Interpreter(model_content=tflite, num_threads=1)
    it.allocate_tensors()
    gi, ci = it.get_input_details()[0], it.get_output_details()[0]
    g_olcek, g_sifir = gi["quantization"]
    kare = int(gi["shape"][1])
    sinif = int(ci["shape"][-1])

    ses = np.load(KOK / "data" / "esc50_16k_float32.npy", mmap_mode="r")
    idx = np.load(KOK / "data" / "oznitelik" / "parca_indeks.npz")
    pencere = round(ayar["pencere"]["uzunluk_s"] * ayar["ses"]["ornekleme_hz"])
    rng = np.random.default_rng(TOHUM)
    siniflar = rng.choice(sinif, size=N_PENCERE, replace=False)
    secim = []
    for s in siniflar:
        aday_sira = np.where((idx["hedef"] == s) & ~idx["sessiz"])[0]
        secim.append(int(rng.choice(aday_sira)))
    pencereler, girisler, cikislar, argmax = [], [], [], []
    for r in secim:
        bas = int(idx["baslangic"][r])
        x = np.clip(np.round(np.asarray(ses[idx["klip"][r], bas:bas + pencere])), -32768, 32767).astype(np.int16)
        lm = oznitelik.logmel(x, ayar, bant, hop)                      # (kare, bant), float64
        assert lm.shape == (kare, bant), lm.shape
        q = np.clip(np.rint(((lm - ort) / sap) / g_olcek) + g_sifir, -128, 127).astype(np.int8)
        it.set_tensor(gi["index"], q[None, :, :, None])
        it.invoke()
        o = it.get_tensor(ci["index"])[0].astype(np.int8)
        pencereler.append(x)
        girisler.append(q.reshape(-1))
        cikislar.append(o)
        argmax.append(int(np.argmax(o)))
    meta = {"aday": aday, "tohum_model": 0, "pencere_sayisi": N_PENCERE, "secim_tohumu": TOHUM,
            "parca_sira": secim, "klip": [int(idx["klip"][r]) for r in secim], "parca": [int(idx["parca"][r]) for r in secim],
            "sinif": [int(idx["hedef"][r]) for r in secim], "pc_argmax": argmax,
            "giris_olcek": float(g_olcek), "giris_sifir": int(g_sifir), "kare": kare, "bant": bant, "hop_ms": hop}
    return meta, tflite, np.stack(pencereler), np.stack(girisler), np.stack(cikislar), ort, sap


def tablo_yaz(ayar, meta, pencereler, girisler, cikislar, ort, sap):
    oz = ayar["oznitelik"]
    bant, hop = meta["bant"], meta["hop_ms"]
    p = ["/* Generated by egitim/kart_son_model.py. Do not edit. */\n#pragma once\n#include <stdint.h>\n",
         f"#define E2E_N {len(pencereler)}\n#define E2E_WINDOW {pencereler.shape[1]}\n#define E2E_FRAMES {meta['kare']}\n"
         f"#define E2E_BANDS {bant}\n#define E2E_HOP {round(hop * ayar['ses']['ornekleme_hz'] / 1000)}\n"
         f"#define E2E_CLASSES {cikislar.shape[1]}\n",
         f"static const float kInScale = {meta['giris_olcek']!r}f;\nstatic const int kInZero = {meta['giris_sifir']};\n",
         dizi("kWindow", "float", get_window(oz["pencere_fonksiyonu"], oz["cerceve_ornek"], fftbins=True))]
    m = oznitelik.mel_matrisi(ayar, bant)
    bas, uz, w = [], [], []
    for satir in m:
        nz = np.nonzero(satir)[0]
        bas.append(nz[0])
        uz.append(nz[-1] - nz[0] + 1)
        w.extend(satir[nz[0]:nz[-1] + 1])
    p += [dizi("kMelStart", "uint16_t", bas), dizi("kMelLen", "uint16_t", uz), dizi("kMelW", "float", w),
          f"static const float kEps = {oznitelik.log_epsilon(ayar, bant)!r}f;\n",
          dizi("kNormMean", "float", ort), dizi("kNormInv", "float", 1.0 / sap),
          dizi("kClass", "int", meta["sinif"]), dizi("kPcArgmax", "int", meta["pc_argmax"]),
          dizi2("kWindows", "int16_t", pencereler), dizi2("kPcInput", "int8_t", girisler),
          dizi2("kPcOutput", "int8_t", cikislar)]
    BASLIK.write_text("".join(p), encoding="ascii")


def ps(eylem, port=None):
    kabuk = shutil.which("pwsh") or shutil.which("powershell")
    komut = [kabuk, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(FW / "run.ps1"), eylem]
    if port:
        komut += ["-Port", port]
    s = subprocess.run(komut, capture_output=True, text=True, encoding="utf-8", errors="replace")
    cikti = s.stdout + s.stderr
    if s.returncode != 0 or "MSys/Mingw" in cikti:
        raise RuntimeError(f"run.ps1 {eylem} başarısız (Git Bash'ten çalıştırmayın):\n" + cikti[-2500:])
    return cikti


def boyut_ozeti():
    """Uygulama ikilisinin boyutu ve idf.py size çıktısı (Flash ve statik RAM)."""
    ikili = FW / "build" / "esp32_a1s_son_model.bin"
    cikti = ps("size")
    ozet = {"uygulama_bin_bayt": ikili.stat().st_size, "uygulama_bolumu_bayt": 0x300000}
    # idf.py size (ESP-IDF 5.5) tablo biçimi: "│ Flash Code │ 157127 │ ..." ; toplam satırı "Total image size: N bytes"
    for anahtar, desen in (("flash_kod", r"Flash Code\s*│\s*(\d+)"), ("flash_veri", r"Flash Data\s*│\s*(\d+)"),
                           ("dram_statik", r"│ DRAM\s*│\s*(\d+)"), ("iram", r"│ IRAM\s*│\s*(\d+)"),
                           ("toplam_imaj", r"Total image size\s*:\s*(\d+)")):
        m = re.search(desen, cikti)
        if m:
            ozet[anahtar] = int(m.group(1))
    ozet["idf_size_cikti"] = cikti[-3000:]
    return ozet


def seri_oku(port, zaman_asimi_s=900):
    import time

    import serial
    satirlar = []
    with serial.Serial(port, 115200, timeout=0.25) as p:
        p.dtr = False
        p.rts = True
        time.sleep(0.2)
        p.rts = False
        basladi = False
        bitis = time.time() + zaman_asimi_s
        while time.time() < bitis:
            ham = p.readline()
            if not ham:
                continue
            s = ham.decode("ascii", errors="replace").strip()
            if s.startswith("BENCH_START"):
                basladi = True
            if basladi and (s.startswith("abort()") or "Guru Meditation" in s):
                raise RuntimeError("kart çöktü: " + s[:200])
            if basladi:
                satirlar.append(s)
            if s == "BENCH_DONE":
                return satirlar
    raise RuntimeError(f"BENCH_DONE gelmedi ({len(satirlar)} satır)")


def coz(satirlar, meta):
    hata = [s for s in satirlar if s.startswith("ERROR")]
    eq = [list(map(int, s.split(",")[1:])) for s in satirlar if s.startswith("EQ,")]
    bench = {s.split(",")[2]: dict(zip(("runs", "median_us", "p95_us", "min_us", "max_us"), map(int, s.split(",")[3:])))
             for s in satirlar if s.startswith("BENCH,e2e,")}
    mem = {s.split(",")[1]: int(s.split(",")[2]) for s in satirlar if s.startswith("MEM,")}
    info = {s.split(",")[1]: ",".join(s.split(",")[2:]) for s in satirlar if s.startswith("INFO,")}
    uyum = sum(1 for e in eq if e[2] == e[3])
    r = {"hatalar": hata, "uyari_satiri": sum(1 for s in satirlar if s.startswith("E (") or "task_wdt" in s),
         "esdegerlik": {"pencere": len(eq), "karar_uyumu": uyum,
                        "giris_farkli_eleman_en_cok": max((e[4] for e in eq), default=None),
                        "giris_en_buyuk_fark": max((e[5] for e in eq), default=None),
                        "cikis_en_buyuk_fark": max((e[6] for e in eq), default=None),
                        "satirlar": eq},
         "sure_us": bench, "bellek": mem, "bilgi": info}
    if "toplam" in bench:
        r["gercek_zaman_faktoru"] = round(1e6 / bench["toplam"]["median_us"], 2)   # 1 s pencere / uçtan uca
        r["karar_araligi_payi"] = round(0.5e6 / bench["toplam"]["p95_us"], 2)      # 0,5 s aralık / P95
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--derle", action="store_true", help="kartsız: tablo + derleme + boyut")
    ap.add_argument("--sadece-tablo", action="store_true")
    args = ap.parse_args()
    ayar = ayarlar.yukle()
    meta, tflite, pencereler, girisler, cikislar, ort, sap = hazirla(ayar)
    tablo_yaz(ayar, meta, pencereler, girisler, cikislar, ort, sap)
    kaynak = ayarlar.sonuc_dizini(ayar, "ptq") / "son" / f"son_{meta['aday']}_t0_model_data.cc"
    shutil.copyfile(kaynak, FW / "main" / "model_data.cc")
    shutil.copyfile(KOK / "firmware" / "esp32_a1s_tflm_bench" / "main" / "model_data.h", FW / "main" / "model_data.h")
    CIKTI.mkdir(parents=True, exist_ok=True)
    (CIKTI / "esdegerlik_pencereleri.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"tablolar: {BASLIK} ({BASLIK.stat().st_size} B), {len(pencereler)} pencere, model {len(tflite)} B; "
          f"bilgisayar argmax = sınıf: {sum(a == s for a, s in zip(meta['pc_argmax'], meta['sinif']))}/{len(pencereler)}")
    if args.sadece_tablo:
        return
    ps("build")
    boyut = boyut_ozeti()
    boyut["tarih"] = datetime.datetime.now().isoformat(timespec="seconds")
    (CIKTI / "son_model_derleme.json").write_text(json.dumps(boyut, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"derlendi: uygulama {boyut['uygulama_bin_bayt']} B / bölüm {boyut['uygulama_bolumu_bayt']} B; "
          + ", ".join(f"{k} {v}" for k, v in boyut.items() if k not in ("idf_size_cikti", "tarih", "uygulama_bin_bayt", "uygulama_bolumu_bayt")))
    if not args.port:
        return
    ps("flash", args.port)
    satirlar = seri_oku(args.port)
    tarih = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    (FW / "logs").mkdir(exist_ok=True)
    (FW / "logs" / f"son_model_{tarih}.log").write_text("\n".join(satirlar), encoding="utf-8")
    r = coz(satirlar, meta) | {"derleme": {k: v for k, v in boyut.items() if k != "idf_size_cikti"}, "tarih": tarih}
    (CIKTI / "son_model_kart.json").write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8")
    t = r["sure_us"].get("toplam", {})
    print(f"eşdeğerlik: karar uyumu {r['esdegerlik']['karar_uyumu']}/{r['esdegerlik']['pencere']}, "
          f"çıkış en büyük fark {r['esdegerlik']['cikis_en_buyuk_fark']} LSB; uçtan uca ortanca "
          f"{t.get('median_us', 0) / 1000:.1f} ms, P95 {t.get('p95_us', 0) / 1000:.1f} ms; hata {r['hatalar'] or 'yok'}")
    if r["hatalar"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
