"""Aşama 2: tüm parçalar için 8 öznitelik matrisini toplu üretir.

Girdi : data/esc50_16k_float32.npy (2000 klip x 80000 örnek, int16 ölçeği, manifest sırası)
Çıktı : data/oznitelik/<aday>.npy   şekil (2000, 9, çerçeve, sütun), float32
        data/oznitelik/parca_indeks.npz   klip, parca, fold, hedef, sessiz (18000 satır)
        deney/oznitelik_ozet.json         şekiller, istatistikler, doğrulama sonuçları
Adaylar: deney/ayarlar.toml [izgara] -> {logmel, mfcc} x {32, 40 bant} x {10, 20 ms}

Bu betik ne YAPMAZ (bilerek):
  - Normalleştirme yapmaz. K-11: bant başına ortalama/sapma yalnızca ilgili turun
    EĞİTİM fold'larından hesaplanır; burada hesaplansaydı test bilgisi sızardı.
  - Sessiz parçaları atmaz (K-12: yalnızca eğitimde atılır). Yalnızca bayrak üretir.
  - Veri artırma (ses düzeyi, zaman kaydırma) yapmaz. O eğitim adımında yapılır.

Doğruluk kapıları (biri başarısızsa betik hata ile biter):
  1. Parça sayısı ve dijital sessiz parça sayısı deney/veri_dogrulama.json ile aynı.
  2. Üretilen şekiller ayarlar.py'nin aday_degerleri() değerleriyle aynı.
  3. Rastgele parçalarda egitim/oznitelik.py (referans kod) ile en büyük fark < 1e-5
     (referans float64, dosyalar float32 saklanır; float32 yuvarlaması ~1e-6 düzeyindedir).
  4. Sonlu olmayan değer yok; dijital sessiz parçaların log-Mel değerleri ln(eps)'e 1e-3'ten
     az sapar (çoğu tam eşit; birkaçı sıfır olmayan alt-LSB örnekler içerir, rapora yazılır).

Çalıştırma (kök klasörden):
    .\\.venv\\Scripts\\python.exe egitim\\oznitelik_toplu.py            # tam üretim
    .\\.venv\\Scripts\\python.exe egitim\\oznitelik_toplu.py --hizli    # 40 klip, geçici klasör
"""
import argparse
import csv
import hashlib
import json
import pathlib
import sys
import tempfile
import time

import numpy as np
from scipy.fft import dct
from scipy.signal import get_window

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ayarlar  # noqa: E402
import oznitelik  # noqa: E402

KOK = pathlib.Path(__file__).resolve().parents[1]
VERI = KOK / "data" / "esc50_16k_float32.npy"
MANIFEST = KOK / "deney" / "esc50_manifest.csv"
DOGRULAMA = KOK / "deney" / "veri_dogrulama.json"
OZET = KOK / "deney" / "oznitelik_ozet.json"
CIKTI_KLASOR = KOK / "data" / "oznitelik"
FARK_ESIGI = 1e-5  # float32 saklama yuvarlamasının üstünde, gerçek bir hatanın altında
BLOK = 25  # aynı anda işlenen klip sayısı (bellek: ~100 MB)


def manifest_oku():
    with open(MANIFEST, encoding="utf-8", newline="") as f:
        satirlar = list(csv.DictReader(f))
    fold = np.array([int(s["fold"]) for s in satirlar])
    hedef = np.array([int(s["target"]) for s in satirlar])
    return fold, hedef


def parca_baslangiclari(ayar):
    ortak = ayarlar.ortak_degerler(ayar)
    sr = ayar["ses"]["ornekleme_hz"]
    adim = round(ayar["pencere"]["egitim_kaydirma_s"] * sr)
    return ortak, [j * adim for j in range(ortak["klip_basina_parca"])]


def sessiz_bayrak(veri, baslar, pencere, esik):
    """(klip, parça) bool: parçadaki tüm örnekler |x| < esik (veri_hazirla.py ile aynı ölçüt)."""
    bayrak = np.zeros((veri.shape[0], len(baslar)), dtype=bool)
    for j, b in enumerate(baslar):
        parca = veri[:, b:b + pencere].astype(np.float64)
        bayrak[:, j] = np.max(np.abs(parca), axis=1) < esik
    return bayrak


def guc_spektrumu(blok, baslar, pencere, kaydirma, ayar):
    """blok (n, örnek) -> (n, parça, çerçeve, kutu) güç spektrumu. Referans kodla aynı işlemler."""
    oz = ayar["oznitelik"]
    cerceve = oz["cerceve_ornek"]
    x = np.asarray(blok, dtype=np.float64) / ayar["ses"]["olcek_boleni"]
    sayi = (pencere - cerceve) // kaydirma + 1
    idx = np.arange(cerceve)[None, :] + kaydirma * np.arange(sayi)[:, None]
    parcalar = np.stack([x[:, b:b + pencere] for b in baslar], axis=1)  # (n, parça, pencere)
    pencere_fn = get_window(oz["pencere_fonksiyonu"], cerceve, fftbins=True)
    cerceveler = parcalar[:, :, idx] * pencere_fn  # (n, parça, çerçeve, 400)
    spektrum = np.fft.rfft(cerceveler, n=oz["fft_boyutu"], axis=3)
    return np.abs(spektrum) ** 2


def sha256(yol, blok=1 << 22):
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for p in iter(lambda: f.read(blok), b""):
            h.update(p)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hizli", action="store_true", help="ilk 40 klip; geçici klasöre yazar, raporu değiştirmez")
    ap.add_argument("--dogrulama-ornek", type=int, default=30, help="referans karşılaştırma için parça sayısı")
    args = ap.parse_args()

    ayar = ayarlar.yukle()
    if ayar.get("acik_kararlar"):
        sys.exit(f"Açık karar var, ölçümden önce kapanmalı: {ayar['acik_kararlar']}")
    aylar = ayarlar.adaylar(ayar)
    ortak, baslar = parca_baslangiclari(ayar)
    pencere = ortak["pencere_ornek"]
    sr = ayar["ses"]["ornekleme_hz"]

    if not VERI.exists():
        sys.exit(f"Veri yok: {VERI}\nÖnce kurulum.ps1 (veya egitim/veri_kur.py) çalıştırın.")
    veri = np.load(VERI, mmap_mode="r")
    fold, hedef = manifest_oku()
    klip = 40 if args.hizli else veri.shape[0]
    assert veri.shape == (2000, 80000) and len(fold) == 2000, f"Beklenmeyen veri şekli {veri.shape}"
    if baslar[-1] + pencere > veri.shape[1]:
        sys.exit("Son parça klip dışına taşıyor; [pencere] ayarlarını kontrol edin.")

    cikti_klasor = pathlib.Path(tempfile.mkdtemp(prefix="oznitelik_hizli_")) if args.hizli else CIKTI_KLASOR
    cikti_klasor.mkdir(parents=True, exist_ok=True)
    print(f"Klip: {klip}, klip başına parça: {len(baslar)}, çıktı: {cikti_klasor}")

    # --- Kapı 1: sessiz parça sayısı
    sessiz = sessiz_bayrak(veri[:klip], baslar, pencere, ayar["sessiz_eleme"]["esik_lsb"])
    print(f"Dijital sessiz parça: {int(sessiz.sum())} / {sessiz.size}")
    if not args.hizli:
        kayitli = json.loads(DOGRULAMA.read_text(encoding="utf-8"))["parcalar"]
        assert sessiz.size == kayitli["toplam"], (sessiz.size, kayitli["toplam"])
        assert int(sessiz.sum()) == kayitli["dijital_sessiz"], (int(sessiz.sum()), kayitli["dijital_sessiz"])
        print("  Kapı 1 geçti: veri_dogrulama.json ile aynı (18000 / 1361).")

    # --- Çıktı dosyalarını aç (memmap): aday -> dizi
    hedef_dizi, beklenen = {}, {}
    for a in aylar:
        d = ayarlar.aday_degerleri(ayar, a)
        beklenen[a.kimlik] = (klip, len(baslar)) + tuple(d["giris_sekli"])
        hedef_dizi[a.kimlik] = np.lib.format.open_memmap(
            cikti_klasor / f"{a.kimlik}.npy", mode="w+", dtype=np.float32, shape=beklenen[a.kimlik])

    # --- Üretim: kaydırma başına güç spektrumunu bir kez hesapla, adaylara dağıt
    kaydirmalar = sorted({a.cerceve_kaydirma_ms for a in aylar})
    t0 = time.time()
    for ks in kaydirmalar:
        kay_ornek = round(ks * sr / 1000)
        mel_m = {b: oznitelik.mel_matrisi(ayar, b) for b in sorted({a.mel_bant for a in aylar})}
        for bas in range(0, klip, BLOK):
            son = min(bas + BLOK, klip)
            guc = guc_spektrumu(veri[bas:son], baslar, pencere, kay_ornek, ayar)
            for a in (x for x in aylar if x.cerceve_kaydirma_ms == ks):
                lm = np.log(guc @ mel_m[a.mel_bant].T + oznitelik.log_epsilon(ayar, a.mel_bant))
                if a.oznitelik_turu == "mfcc":
                    lm = dct(lm, type=2, norm="ortho", axis=-1)[..., :ayar["oznitelik"]["mfcc_katsayi"]]
                hedef_dizi[a.kimlik][bas:bas + len(lm)] = lm.astype(np.float32)
        print(f"  kaydırma {ks} ms tamam ({time.time() - t0:.0f} s)")
    for d in hedef_dizi.values():
        d.flush()

    # --- Kapı 2, 4: şekil, sonlu değer, sessiz parça değeri
    rapor = {}
    for a in aylar:
        dizi = np.load(cikti_klasor / f"{a.kimlik}.npy", mmap_mode="r")
        assert dizi.shape == beklenen[a.kimlik], (a.kimlik, dizi.shape, beklenen[a.kimlik])
        sonlu_degil = int((~np.isfinite(dizi)).sum())
        assert sonlu_degil == 0, f"{a.kimlik}: {sonlu_degil} sonlu olmayan değer"
        satir = {"sekil": list(dizi.shape), "min": float(dizi.min()), "max": float(dizi.max()),
                 "ortalama": float(dizi.mean()), "std": float(dizi.std())}
        if a.oznitelik_turu == "logmel" and sessiz.any():
            taban = np.float32(np.log(oznitelik.log_epsilon(ayar, a.mel_bant)))
            # Sessiz = tüm örnekler < 0,5 LSB. Çoğu parça tam sıfırdır (değer = ln(eps)); az sayıda parçada
            # yeniden örnekleme artığı sıfır olmayan alt-LSB örnekler bırakır, enerji ~1e-9 olur ve değer
            # ln(eps)'ten çok az sapar. Kapı: sapma 1e-3'ten küçük olmalı.
            sapma = np.abs(np.asarray(dizi)[sessiz].astype(np.float64) - float(taban))
            assert sapma.max() < 1e-3, f"{a.kimlik}: sessiz parça tabanından sapma {sapma.max():.2e}"
            satir["sessiz_parca_taban_ln_eps"] = float(taban)
            satir["sessiz_parca_tam_taban_orani"] = float(np.mean(sapma == 0.0))
            satir["sessiz_parca_en_buyuk_sapma"] = float(sapma.max())
        rapor[a.kimlik] = satir
    print("Kapı 2 ve 4 geçti: şekiller ayarlar.py ile aynı, sonlu olmayan değer yok, sessiz parça tabanı ≈ ln(eps) (sapma < 1e-3).")

    # --- Kapı 3: referans kodla rastgele parça karşılaştırması
    rng = np.random.default_rng(0)
    secim = [(int(rng.integers(klip)), int(rng.integers(len(baslar)))) for _ in range(args.dogrulama_ornek)]
    en_buyuk = {a.kimlik: 0.0 for a in aylar}
    for k, j in secim:
        parca = np.asarray(veri[k, baslar[j]:baslar[j] + pencere], dtype=np.float64)
        for a in aylar:
            fn = oznitelik.mfcc if a.oznitelik_turu == "mfcc" else oznitelik.logmel
            ref = fn(parca, ayar, a.mel_bant, a.cerceve_kaydirma_ms)
            ours = np.load(cikti_klasor / f"{a.kimlik}.npy", mmap_mode="r")[k, j].astype(np.float64)
            en_buyuk[a.kimlik] = max(en_buyuk[a.kimlik], float(np.max(np.abs(ref - ours))))
    # float32 saklama farkı ~1e-6 düzeyinde; referans float64'tür, bu yüzden eşik float32'ye göredir.
    for kimlik, fark in en_buyuk.items():
        rapor[kimlik]["referans_en_buyuk_fark"] = fark
    if max(en_buyuk.values()) > FARK_ESIGI:
        sys.exit(f"Referans kodla fark büyük: {en_buyuk}")
    print(f"Kapı 3 geçti: {len(secim)} parça x 8 aday, referans koddan en büyük fark "
          f"{max(en_buyuk.values()):.2e} (float32 saklama kaynaklı).")

    # --- İndeks dosyası
    klip_no = np.repeat(np.arange(klip), len(baslar))
    parca_no = np.tile(np.arange(len(baslar)), klip)
    np.savez(cikti_klasor / "parca_indeks.npz", klip=klip_no, parca=parca_no, baslangic=np.array(baslar)[parca_no],
             fold=fold[:klip][klip_no], hedef=hedef[:klip][klip_no], sessiz=sessiz.reshape(-1))

    if args.hizli:
        print(f"Hızlı mod: rapor yazılmadı. Geçici klasör: {cikti_klasor}")
        return
    for a in aylar:
        rapor[a.kimlik]["sha256"] = sha256(cikti_klasor / f"{a.kimlik}.npy")
        rapor[a.kimlik]["bayt"] = (cikti_klasor / f"{a.kimlik}.npy").stat().st_size
    OZET.write_text(json.dumps({
        "kaynak_veri": VERI.name, "klip": klip, "klip_basina_parca": len(baslar), "toplam_parca": klip * len(baslar),
        "dijital_sessiz_parca": int(sessiz.sum()), "parca_baslangic_ornek": baslar,
        "normalizasyon": "yapilmadi (K-11: yalnizca turun egitim fold'larindan, egitim adiminda)",
        "referans_fark_esigi": FARK_ESIGI, "adaylar": rapor}, indent=2, ensure_ascii=False), encoding="utf-8")
    toplam_mb = sum(v["bayt"] for v in rapor.values()) / 1e6
    print(f"Rapor: {OZET.relative_to(KOK)} | toplam disk: {toplam_mb:.0f} MB")


if __name__ == "__main__":
    main()
