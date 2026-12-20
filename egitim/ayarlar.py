"""Reads deney/ayarlar.toml, checks it and derives the pipeline sizes.

Purpose: every Python step (data, features, training) and the board firmware
must use the same parameters. This module is the single reader of
deney/ayarlar.toml: it validates the values, computes derived quantities
(frame count, buffer bytes, latency limit, lowest Mel band width) and can write
a C header so the firmware is generated from the same file.

Usage (Python 3.11+, no extra packages):
    python egitim/ayarlar.py                         # summary of all candidates
    python egitim/ayarlar.py --c-header out.h --aday logmel 40 20
"""
import argparse
import itertools
import math
import pathlib
import sys
import tomllib
from dataclasses import dataclass

VARSAYILAN_YOL = pathlib.Path(__file__).resolve().parents[1] / "deney" / "ayarlar.toml"


@dataclass(frozen=True)
class Aday:
    oznitelik_turu: str
    mel_bant: int
    cerceve_kaydirma_ms: int

    @property
    def kimlik(self):
        return f"{self.oznitelik_turu}_b{self.mel_bant}_h{self.cerceve_kaydirma_ms}"


def yukle(yol=VARSAYILAN_YOL):
    # utf-8-sig: Windows editörlerinin eklediği BOM işaretini de kabul eder.
    ayar = tomllib.loads(pathlib.Path(yol).read_text(encoding="utf-8-sig"))
    denetle(ayar)
    return ayar


def sonuc_dizini(ayar, ad):
    """Sonuç dizini tarif sürümüne göre: v1 -> deney/<ad>, v2 -> deney/<ad>_v2 (v1 çıktıları değişmez)."""
    surum = ayar.get("egitim_tarifi", {}).get("tarif_surumu", "v1")
    kok = VARSAYILAN_YOL.parent
    return kok / ad if surum == "v1" else kok / f"{ad}_{surum}"


def tarif_isi_alanlari(ayar):
    """v2'de eğitim işine eklenecek Evre 2 alanları; v1'de boş sözlük."""
    t = ayar.get("egitim_tarifi", {})
    if t.get("tarif_surumu", "v1") == "v1":
        return {}
    return {"ev2_lr": float(t["ev2_secilen_lr"]), "ev2_sabir": int(t["ev2_sabir"]),
            "ev2_max_epoch": int(t["ev2_max_epoch"])}


def _tam_sayi_mi(deger):
    return abs(deger - round(deger)) < 1e-9


def denetle(ayar):
    sr = ayar["ses"]["ornekleme_hz"]
    oz = ayar["oznitelik"]
    pen = ayar["pencere"]
    klip = ayar["veri"]["klip_suresi_s"]
    hatalar = []

    if oz["fmax_hz"] > sr / 2:
        hatalar.append(f"fmax_hz ({oz['fmax_hz']}) Nyquist sınırını ({sr / 2}) aşıyor")
    if not 0 <= oz["fmin_hz"] < oz["fmax_hz"]:
        hatalar.append("fmin_hz, 0 ile fmax_hz arasında olmalı")
    if oz["cerceve_ornek"] > oz["fft_boyutu"]:
        hatalar.append("cerceve_ornek, fft_boyutu'ndan büyük olamaz")
    if oz["mel_formulu"] not in ("htk", "slaney"):
        hatalar.append("mel_formulu 'htk' veya 'slaney' olmalı")
    for ad in ("uzunluk_s", "egitim_kaydirma_s", "kart_karar_araligi_s"):
        if not _tam_sayi_mi(pen[ad] * sr):
            hatalar.append(f"pencere.{ad} × ornekleme_hz tam sayı örnek vermeli")
    if not 0 < pen["uzunluk_s"] <= klip:
        hatalar.append("pencere.uzunluk_s, 0 ile klip süresi arasında olmalı")
    if pen["kart_karar_araligi_s"] > pen["uzunluk_s"]:
        hatalar.append("kart_karar_araligi_s pencere uzunluğundan büyükse ses atlanır")
    for hop in ayar["izgara"]["cerceve_kaydirma_ms"]:
        if not _tam_sayi_mi(hop * sr / 1000):
            hatalar.append(f"cerceve_kaydirma_ms={hop} tam sayı örnek vermiyor")
    for anahtar in ("model_derinlik", "model_genislik"):
        liste = ayar["izgara"].get(anahtar)
        if not liste or any(not isinstance(v, int) or v < 1 for v in liste) or len(set(liste)) != len(liste):
            hatalar.append(f"izgara.{anahtar}, tekrarsız pozitif tam sayılardan oluşan dolu bir liste olmalı")
    for bant in ayar["izgara"]["mel_bant"]:
        if "mfcc" in ayar["izgara"]["oznitelik_turu"] and oz["mfcc_katsayi"] > bant:
            hatalar.append(f"mfcc_katsayi, mel_bant={bant} değerinden büyük olamaz")
        eps = oz["log_epsilon"]
        if isinstance(eps, dict) and f"b{bant}" not in eps:
            hatalar.append(f"log_epsilon tablosunda b{bant} yok")
    if hatalar:
        raise ValueError("ayarlar.toml hatalı:\n  - " + "\n  - ".join(hatalar))


def adaylar(ayar):
    iz = ayar["izgara"]
    return [Aday(*k) for k in itertools.product(
        iz["oznitelik_turu"], iz["mel_bant"], iz["cerceve_kaydirma_ms"])]


def hz_to_mel(f, formul):
    if formul == "htk":
        return 2595.0 * math.log10(1.0 + f / 700.0)
    adim, kirilma = 200.0 / 3.0, 1000.0
    log_adim = math.log(6.4) / 27.0
    if f < kirilma:
        return f / adim
    return kirilma / adim + math.log(f / kirilma) / log_adim


def mel_to_hz(m, formul):
    if formul == "htk":
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    adim, kirilma = 200.0 / 3.0, 1000.0
    log_adim = math.log(6.4) / 27.0
    if m < kirilma / adim:
        return m * adim
    return kirilma * math.exp(log_adim * (m - kirilma / adim))


def ortak_degerler(ayar):
    sr = ayar["ses"]["ornekleme_hz"]
    pen = ayar["pencere"]
    veri = ayar["veri"]
    pencere_ornek = round(pen["uzunluk_s"] * sr)
    parca = int((veri["klip_suresi_s"] - pen["uzunluk_s"]) / pen["egitim_kaydirma_s"] + 1e-9) + 1
    return {
        "pencere_ornek": pencere_ornek,
        "kart_karar_ornek": round(pen["kart_karar_araligi_s"] * sr),
        "ses_tamponu_bayt": pencere_ornek * 2,
        "klip_basina_parca": parca,
        "toplam_parca": parca * veri["klip_sayisi"],
        "gecikme_max_ms": pen["kart_karar_araligi_s"] * 1000.0,
        "fft_kutu": ayar["oznitelik"]["fft_boyutu"] // 2 + 1,
        "fft_kutu_araligi_hz": sr / ayar["oznitelik"]["fft_boyutu"],
    }


def aday_degerleri(ayar, aday):
    sr = ayar["ses"]["ornekleme_hz"]
    oz = ayar["oznitelik"]
    pencere_ornek = round(ayar["pencere"]["uzunluk_s"] * sr)
    kaydirma = round(aday.cerceve_kaydirma_ms * sr / 1000)
    cerceve = (pencere_ornek - oz["cerceve_ornek"]) // kaydirma + 1
    sutun = oz["mfcc_katsayi"] if aday.oznitelik_turu == "mfcc" else aday.mel_bant

    alt = hz_to_mel(oz["fmin_hz"], oz["mel_formulu"])
    ust = hz_to_mel(oz["fmax_hz"], oz["mel_formulu"])
    adim = (ust - alt) / (aday.mel_bant + 1)
    en_dar_hz = mel_to_hz(alt + 2 * adim, oz["mel_formulu"]) - oz["fmin_hz"]
    return {
        "kaydirma_ornek": kaydirma,
        "cerceve_sayisi": cerceve,
        "giris_sekli": (cerceve, sutun),
        "giris_int8_bayt": cerceve * sutun,
        "en_dar_bant_hz": en_dar_hz,
        "en_dar_bant_kutu": en_dar_hz / (sr / oz["fft_boyutu"]),
    }


def ozet(ayar):
    o = ortak_degerler(ayar)
    satirlar = [
        "Ortak değerler",
        f"  pencere: {o['pencere_ornek']} örnek, ses tamponu {o['ses_tamponu_bayt']} B",
        f"  klip başına {o['klip_basina_parca']} parça, toplam {o['toplam_parca']} parça",
        f"  kart karar aralığı {o['kart_karar_ornek']} örnek -> Gecikme_max {o['gecikme_max_ms']:.0f} ms",
        f"  FFT: {o['fft_kutu']} kutu, {o['fft_kutu_araligi_hz']:.2f} Hz aralık",
        "",
        f"{'Aday':<20}{'giriş':>10}{'INT8 B':>9}{'en dar bant':>14}{'kutu':>7}",
    ]
    for aday in adaylar(ayar):
        d = aday_degerleri(ayar, aday)
        sekil = f"{d['giris_sekli'][0]}x{d['giris_sekli'][1]}"
        uyari = "  < 2 kutu!" if d["en_dar_bant_kutu"] < 2 else ""
        satirlar.append(f"{aday.kimlik:<20}{sekil:>10}{d['giris_int8_bayt']:>9}"
                        f"{d['en_dar_bant_hz']:>11.1f} Hz{d['en_dar_bant_kutu']:>7.2f}{uyari}")
    iz = ayar["izgara"]
    n_model = len(iz["model_derinlik"]) * len(iz["model_genislik"])
    satirlar += ["",
                 f"Model ızgarası: derinlik {iz['model_derinlik']} x genişlik {iz['model_genislik']} = {n_model} boyut",
                 f"Toplam aday: {n_model} x {len(adaylar(ayar))} öznitelik = {n_model * len(adaylar(ayar))}"]
    if ayar.get("acik_kararlar"):
        satirlar += ["", "AÇIK KARARLAR (ölçümden önce kapanmalı):"]
        satirlar += [f"  - {k}" for k in ayar["acik_kararlar"]]
    return "\n".join(satirlar)


def c_basligi(ayar, aday):
    o = ortak_degerler(ayar)
    d = aday_degerleri(ayar, aday)
    oz = ayar["oznitelik"]
    kart = ayar["kart"]
    mono = {"ortalama": 0, "sol": 1, "sag": 2}[kart["mono_yontemi"]]
    tanimlar = {
        "PIPE_SAMPLE_RATE_HZ": ayar["ses"]["ornekleme_hz"],
        "PIPE_SCALE_DIVISOR": ayar["ses"]["olcek_boleni"],
        "PIPE_WINDOW_SAMPLES": o["pencere_ornek"],
        "PIPE_DECISION_SAMPLES": o["kart_karar_ornek"],
        "PIPE_LATENCY_MAX_MS": int(o["gecikme_max_ms"]),
        "PIPE_FRAME_SAMPLES": oz["cerceve_ornek"],
        "PIPE_HOP_SAMPLES": d["kaydirma_ornek"],
        "PIPE_FRAME_COUNT": d["cerceve_sayisi"],
        "PIPE_FFT_SIZE": oz["fft_boyutu"],
        "PIPE_FFT_BINS": o["fft_kutu"],
        "PIPE_MEL_BANDS": aday.mel_bant,
        "PIPE_FEATURE_COLUMNS": d["giris_sekli"][1],
        "PIPE_USE_MFCC": int(aday.oznitelik_turu == "mfcc"),
        "PIPE_MONO_MODE": mono,
        "PIPE_MIC_GAIN_DB": kart["mikrofon_kazanc_db"],
        "PIPE_CPU_MHZ": kart["cpu_mhz"],
    }
    satirlar = [
        "/* Generated by egitim/ayarlar.py from deney/ayarlar.toml. Do not edit. */",
        f"/* Candidate: {aday.kimlik} */",
        "#pragma once",
        "",
    ]
    satirlar += [f"#define {ad} {deger}" for ad, deger in tanimlar.items()]
    satirlar.append(f"#define PIPE_FMIN_HZ {oz['fmin_hz']}f")
    satirlar.append(f"#define PIPE_FMAX_HZ {oz['fmax_hz']}f")
    eps = oz["log_epsilon"]
    eps = eps[f"b{aday.mel_bant}"] if isinstance(eps, dict) else eps
    satirlar.append(f"#define PIPE_LOG_EPSILON {eps:g}f")
    return "\n".join(satirlar) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ayar", default=VARSAYILAN_YOL)
    parser.add_argument("--c-header", dest="c_header")
    parser.add_argument("--aday", nargs=3, metavar=("TUR", "BANT", "KAYDIRMA_MS"))
    args = parser.parse_args()

    ayar = yukle(args.ayar)
    print(ozet(ayar))
    if args.c_header:
        if not args.aday:
            sys.exit("--c-header için --aday TUR BANT KAYDIRMA_MS gerekli")
        aday = Aday(args.aday[0], int(args.aday[1]), int(args.aday[2]))
        if aday not in adaylar(ayar):
            sys.exit(f"{aday.kimlik} ızgarada yok")
        pathlib.Path(args.c_header).write_text(c_basligi(ayar, aday), encoding="utf-8")
        print(f"\nC başlığı yazıldı: {args.c_header}")


if __name__ == "__main__":
    main()
