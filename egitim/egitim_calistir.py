"""Aşama 6 yürütücüsü: K-8 iki aşamalı eleme + son eğitim (deney/ayarlar.toml [secim]).

Her dış tur (test fold'u 1..5) için sırayla:
  Aşama 1: bütçedeki tüm adaylar, iç tur 1, tek tohum.
  Aşama 2: aşama 1 doğrulama Macro-F1'ine (parça düzeyi) göre en iyi N aday, iç tur 2-4.
           O dış turun modeli: 4 iç turun ortalama doğrulama Macro-F1'i en yüksek aday
           (eşitlikte düşük uçtan uca gecikme).
  Aşama 3: seçilen model tüm eğitim fold'larında (4 fold) 3 tohumla, SABİT epoch
           (= 4 iç turdaki en iyi epoch'ların ortancası) eğitilir; test fold'unda değerlendirilir.
Referans sistemler (--referans b|a|hepsi, ayarlar.toml [secim] referans_a/referans_b): önerilen yöntemle aynı
protokol, ana koşuyla AYNI iş anahtarlarını paylaşır (aynı iş iki kez koşmaz):
  (b) sabit aday: iç tur 1-4 (anahtar 1|..|1 ve 2|..|2-4), sonra 3 tohumla aşama 3 (anahtar Rb|..).
  (a) bütçe farkındalıksız: 96 adayın tümü aşama 1 (ana 84 + bütçe dışı 12), ilk N doğruluğa göre aşama 2,
      en iyi doğrulama F1'li aday 3 tohumla aşama 3 (anahtar Ra|..; secim_dis<k>_refa.json).
Referans modelleri modeller_referans/ altına gider (PTQ/QAT bunları işlemez).
İç tur i: doğrulama = test dışındaki fold'ların i-inci'si (Rehber 9.3 tablosu), eğitim = kalan 3.

Bütçedeki aday: Invoke ortancası + öznitelik süresi <= gecikme_max_ms, model Flash sınırında,
arena dahiliyse <= eşik, PSRAM ise <= ram_max (deney/onelme/sonuclar.csv, oznitelik_sure.csv).

Sonuçlar deney/egitim/sonuclar_<makine>.jsonl dosyasına satır satır eklenir (eski tek dosya
sonuclar.jsonl de okunur); kesilirse kaldığı yerden sürer (yapılmış işler atlanır). Hatalı işler
kayda geçer ama yapılmış sayılmaz.

Çok makine: her makine bir işi başlatmadan önce talepler_<makine>.jsonl'a "aldım" yazar; başka
makinenin canlı talebi olan iş atlanır (gorev_takip.py). Makineler arası eşitleme git ile:
    --senkron            kendi dosyalarını commit'le, çek, it, çık
    --oto-senkron DK     çalışırken her DK dakikada aynısını yap (eğitimde VARSAYILAN AÇIK, 5 dk;
                         --senkron-yok ile kapatılır, --duman'da kapalı)
    --durum              iş tablosu: bitti / çalışıyor (kimde) / sahipsiz / bekliyor
    --birak              bu makinenin canlı taleplerini bırak (makineyi kapatmadan önce)
    --makine AD          makine adı (vars. bilgisayar adı), --talep-sure-dk N (vars. 120)
    --bekle DK           işler başka makinede bitene kadar DK dakikada bir yokla (VARSAYILAN AÇIK, 10 dk;
                         --bekleme-yok ile kapatılır)

Kullanım (kök klasörden):
    .\\.venv\\Scripts\\python.exe egitim\\egitim_calistir.py --liste              # iş sayıları ve süre tahmini
    .\\.venv\\Scripts\\python.exe egitim\\egitim_calistir.py --dis-tur 1            # dış tur 1, tüm aşamalar
    .\\.venv\\Scripts\\python.exe egitim\\egitim_calistir.py --asama 1 --dis-tur 1  # yalnız aşama 1
    .\\.venv\\Scripts\\python.exe egitim\\egitim_calistir.py --rapor                # K-9 ve özet
    .\\.venv\\Scripts\\python.exe egitim\\egitim_calistir.py --isci 2   # takım çalışması (oto-senkron ve bekle zaten açık)
Seçenekler: --isci N (paralel eğitim; her biri 22/N iş parçacığı), --duman (küçük deneme,
deney/egitim_duman/ içine yazar), --dizin DIR.
"""
import argparse
import collections
import concurrent.futures as cf
import csv
import datetime
import json
import multiprocessing as mp
import os
import pathlib
import statistics
import sys
import time
import zlib

KOK = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ayarlar  # noqa: E402
import gorev_takip  # noqa: E402

ONELME = KOK / "deney" / "onelme"
REF_SURE_S = 396.0          # egitim_deneme.py: logmel_b40_h20_d4_w64, 29 epoch
REF_MAC = 9632000


def mac(r):
    h, w = (-(-int(v) // 2) for v in r["giris_sekli"].split("x"))
    g, d = int(r["genislik"]), int(r["derinlik"])
    return h * w * g * 9 + d * (h * w * g * 9 + h * w * g * g)


def butcedeki_adaylar(ayar):
    """[(aday, gecikme_ms, mac)] gecikme = Invoke + öznitelik; bütçe sınırları ayarlar.toml'dan."""
    b = ayar["butce"]
    oz = {r["aday"]: float(r["ortanca_us"]) / 1000 for r in csv.DictReader(open(ONELME / "oznitelik_sure.csv", encoding="utf-8"))}
    sonuc = []
    for r in csv.DictReader(open(ONELME / "sonuclar.csv", encoding="utf-8")):
        if r["hata"] or not r["invoke_ortanca_ms"]:
            continue
        gecikme = float(r["invoke_ortanca_ms"]) + oz[f"{r['oznitelik']}_b{r['bant']}_h{r['kaydirma_ms']}"]
        arena = int(r["arena_bayt"])
        yer_ok = arena + 1024 <= b["arena_dahili_esik_bayt"] if r["kural_yeri"] == "dahili" else arena <= b["ram_max_bayt"]
        if gecikme <= b["gecikme_max_ms"] and int(r["tflite_bayt"]) <= b["flash_max_model_bayt"] and yer_ok:
            sonuc.append((r["aday"], gecikme, mac(r)))
    return sorted(sonuc, key=lambda a: (a[0].rsplit("_d", 1)[0], a[2]))   # öznitelik gruplu (önbellek)


def kalan_foldlar(dis):
    return [f for f in range(1, 6) if f != dis]


def ic_tur(dis, i):
    kalan = kalan_foldlar(dis)
    val = kalan[i - 1]
    return [f for f in kalan if f != val], val


class Depo:
    """Tüm makinelerin sonuclar*.jsonl dosyalarını okur; yalnız kendi dosyasına yazar."""

    def __init__(self, dizin, makine):
        self.dizin = pathlib.Path(dizin)
        self.dizin.mkdir(parents=True, exist_ok=True)
        self.makine = makine
        self.yol = self.dizin / f"sonuclar_{makine}.jsonl"
        self.kayit = {}
        self.yenile()

    @staticmethod
    def _once(r):
        return (r.get("tarih", ""), r.get("makine", ""))

    def yenile(self):
        """Aynı iş birden çok kez koşmuşsa (devralınan iş, eşitleme yarışı) en erken biten kayıt
        kullanılır: dosya adlarından bağımsız, her makinede aynı seçim."""
        kayit = {}
        with gorev_takip.KILIT:
            for yol in sorted(self.dizin.glob("sonuclar*.jsonl")):
                for s in yol.read_text(encoding="utf-8").splitlines():
                    if s.strip():
                        try:
                            r = json.loads(s)
                        except ValueError:      # yarım yazılmış satır
                            continue
                        if not r.get("hata"):
                            a = r["anahtar"]
                            if a not in kayit or self._once(r) < self._once(kayit[a]):
                                kayit[a] = r
        self.kayit = kayit

    def ekle(self, r):
        r["tarih"] = datetime.datetime.now().isoformat(timespec="seconds")
        r["makine"] = self.makine
        with gorev_takip.KILIT:
            with open(self.yol, "a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            if not r.get("hata"):
                a = r["anahtar"]
                if a not in self.kayit or self._once(r) < self._once(self.kayit[a]):
                    self.kayit[a] = r


def anahtar(asama, dis, ic, aday, tohum):
    return f"{asama}|{dis}|{ic}|{aday}|{tohum}"


def is_olustur(asama, dis, ic, aday, tohum, args, sabit_epoch=None, model_yolu=None, sabit_epoch2=None):
    if asama == 3:
        egitim, val, test = kalan_foldlar(dis), None, dis
    else:
        egitim, val = ic_tur(dis, ic)
        test = None
    is_ = {"anahtar": anahtar(asama, dis, ic, aday, tohum), "asama": asama, "dis_tur": dis, "ic_tur": ic,
           "aday": aday, "tohum": tohum, "dis_test": dis, "egitim_foldlari": egitim, "val_fold": val,
           "test_fold": test, "max_epoch": args.max_epoch, "sabit_epoch": sabit_epoch, "model_yolu": model_yolu}
    is_.update(ayarlar.tarif_isi_alanlari(args.ayar))     # v2: Evre 2 alanları (v1'de boş)
    if is_.get("ev2_lr") and asama == 3:
        is_["sabit_epoch2"] = sabit_epoch2
    return is_


def senkron(depo, takip, args, zorla=False):
    if zorla or gorev_takip.senkron_zamani_mi(args.oto_senkron):
        msg = gorev_takip.git_senkron(depo.dizin, depo.makine, KOK)
        print(f"[senkron] {msg}", flush=True)
        depo.yenile()
        takip.yenile()


ARDISIK_HATA_SINIRI = 3     # art arda bu kadar iş hata verirse yeni iş alma (ortam sorunu: eksik dosya vb.)


def on_kontrol(adaylar):
    """Eğitimden önce öznitelik dosyaları var mı? Yoksa her iş saniyeler içinde hata verip kuyruk boşa harcanır."""
    oz = KOK / "data" / "oznitelik"
    gerek = ["parca_indeks.npz"] + sorted({"_".join(a.split("_")[:3]) + ".npy" for a, _, _ in adaylar})
    eksik = [g for g in gerek if not (oz / g).exists()]
    if eksik:
        sys.exit(f"öznitelik dosyaları eksik ({oz}): {', '.join(eksik)}\n"
                 f"önce çalıştırın: .\\.venv\\Scripts\\python.exe egitim\\oznitelik_toplu.py")


def calistir(isler, depo, takip, args, etiket):
    """İşleri (yapılmamış ve başka makinede olmayanları) sırayla/paralel çalıştırır.
    Döner: (hata sayısı, başka makinede sürenler, bu çağrıda bitirilen iş sayısı).
    İşler tembel dağıtılır: bir iş, işçiye verilmeden hemen önce talep edilir."""
    def bekleyenler():
        depo.yenile()
        takip.yenile()
        return [i for i in isler if i["anahtar"] not in depo.kayit]

    def baskasinda():
        return sum(1 for i in bekleyenler() if takip.baskasinda(i["anahtar"]))

    bekleyen = bekleyenler()
    if not bekleyen:
        return 0, 0, 0
    n = len(bekleyen)
    print(f"[{etiket}] {n} iş kaldı ({len(isler) - n} yapılmış), işçi {args.isci}, makine {depo.makine}", flush=True)
    t0, bitti, hata = time.time(), 0, 0
    ardisik = 0
    denenen = set()
    kayma = zlib.crc32(depo.makine.encode()) % max(1, len(bekleyen))    # makineler farklı yerden başlasın
    from egitim_cekirdek import egit
    parcacik = max(1, (os.cpu_count() or 4) // args.isci)

    def kaydet(sonuc, is_):
        nonlocal bitti, hata, ardisik
        ardisik = ardisik + 1 if sonuc.get("hata") else 0
        sonuc.update({k: is_[k] for k in ("asama", "dis_tur", "ic_tur", "val_fold")})
        depo.ekle(sonuc)
        if sonuc.get("hata"):
            takip.birak(is_["anahtar"])     # hatalı iş: başka makine (ya da sonraki çalıştırma) alabilsin
        else:
            takip.bitti(is_["anahtar"])
        bitti += 1
        hata += bool(sonuc.get("hata"))
        gecen = time.time() - t0
        kalan = gecen / bitti * max(0, n - bitti)
        ozet = sonuc.get("hata") or f"F1 {sonuc.get('val_f1_parca', sonuc.get('test_f1_klip', '-'))}, {sonuc.get('epoch_sayisi')} epoch, {sonuc.get('egitim_sure_s')} s"
        print(f"[{etiket}] {bitti}/{n} {is_['aday']} t{is_['tohum']} d{is_['dis_tur']}i{is_['ic_tur']}: {ozet}  (kalan ~{kalan / 60:.0f} dk)", flush=True)

    def sonraki(aktif):
        """Sıradaki alınabilir iş: yapılmamış, bu çağrıda denenmemiş, çalışmayan, başkasında olmayan.
        Başka makinede yarım kalmış (nabzı kesilmiş / bırakılmış) işler, yeni işler bitince alınır."""
        if ardisik >= ARDISIK_HATA_SINIRI:
            print(f"[{etiket}] art arda {ardisik} iş hata verdi; yeni iş alınmıyor (ortamı kontrol edin)", flush=True)
            return None
        liste = bekleyenler()
        liste = liste[kayma % len(liste):] + liste[:kayma % len(liste)] if liste else liste
        liste.sort(key=lambda i: takip.yarim_kalmis(i["anahtar"]))     # kararlı: yeniler önce
        for is_ in liste:
            a = is_["anahtar"]
            if a in denenen or a in aktif or takip.baskasinda(a):
                continue
            denenen.add(a)
            if not takip.al(a):             # atomik talepte başka makine önce aldı (ya da bitirmiş)
                continue
            return is_
        return None

    senkron(depo, takip, args, zorla=bool(args.oto_senkron))
    try:
        if args.isci == 1:
            while (is_ := sonraki(set())) is not None:
                kaydet(egit(is_, parcacik), is_)
                senkron(depo, takip, args)
        else:
            with cf.ProcessPoolExecutor(args.isci, mp_context=mp.get_context("spawn")) as ex:
                aktif = {}                                  # future -> iş
                while True:
                    while len(aktif) < args.isci:
                        is_ = sonraki({v["anahtar"] for v in aktif.values()})
                        if is_ is None:
                            break
                        aktif[ex.submit(egit, is_, parcacik)] = is_
                    if not aktif:
                        break
                    bitenler, _ = cf.wait(aktif, return_when=cf.FIRST_COMPLETED)
                    for fut in bitenler:
                        is_ = aktif.pop(fut)
                        kaydet(fut.result(), is_)
                    senkron(depo, takip, args)
    finally:
        # çökme / Ctrl+C: bitmemiş taleplerimi bırak ki takım arkadaşı hemen alabilsin
        depo.yenile()
        takip.birak_hepsi([i["anahtar"] for i in isler if i["anahtar"] not in depo.kayit])
        if args.oto_senkron:
            senkron(depo, takip, args, zorla=True)
    return hata, baskasinda(), bitti


def asama1_siralama(depo, dis, adaylar):
    s = []
    for a, gec, _ in adaylar:
        r = depo.kayit.get(anahtar(1, dis, 1, a, 0))
        if r:
            s.append((-r["val_f1_parca"], r["val_kayip"], a))
    return [a for _, _, a in sorted(s)]


def asama2_secim(depo, dis, adaylar, top):
    gec = {a: g for a, g, _ in adaylar}
    sira = asama1_siralama(depo, dis, adaylar)[:top]
    tablo = []
    for a in sira:
        rs = [depo.kayit[anahtar(2 if i > 1 else 1, dis, i, a, 0)] for i in range(1, 5)]
        tablo.append({"aday": a, "ort_val_f1": statistics.mean(r["val_f1_parca"] for r in rs),
                      "ort_val_kayip": statistics.mean(r["val_kayip"] for r in rs),
                      "ic_f1": [r["val_f1_parca"] for r in rs], "en_iyi_epoch": [r["en_iyi_epoch"] for r in rs],
                      **({"ev2_F": [r["ev2_F"] for r in rs]} if all("ev2_F" in r for r in rs) else {}),
                      "gecikme_ms": gec[a]})
    tablo.sort(key=lambda t: (-round(t["ort_val_f1"], 4), t["gecikme_ms"], t["aday"]))
    return tablo


def _tamam(isler, depo):
    return all(i["anahtar"] in depo.kayit for i in isler)


def asama_isleri(dis, adaylar, depo, args, ayar):
    """{aşama: iş listesi}; sonraki aşama, öncekinin bitmesiyle belirlenebilir olur (yoksa anahtar yok)."""
    sec = ayar["secim"]
    top = args.asama2_aday or sec["egitim_asama2_aday"]
    tohum_son = args.tohum_son or sec["egitim_tohum_sayisi_son"]
    r = {1: [is_olustur(1, dis, 1, a, 0, args) for a, _, _ in adaylar]}
    if not _tamam(r[1], depo):
        return r
    sira = asama1_siralama(depo, dis, adaylar)[:top]
    r[2] = [is_olustur(2, dis, i, a, 0, args) for a in sira for i in (2, 3, 4)]
    yol = depo.dizin / f"secim_dis{dis}.json"
    if _tamam(r[2], depo) and yol.exists():
        secim = json.loads(yol.read_text(encoding="utf-8"))
        secilen = secim["secilen"]
        sec_aday = next(t for t in secim["adaylar"] if t["aday"] == secilen)
        epoch = round(statistics.median(sec_aday["en_iyi_epoch"]))
        f_ep = round(statistics.median(sec_aday["ev2_F"])) if "ev2_F" in sec_aday else None
        r[3] = [is_olustur(3, dis, 0, secilen, t, args, sabit_epoch=epoch, sabit_epoch2=f_ep,
                           model_yolu=str(depo.dizin / "modeller" / f"dis{dis}_{secilen}_t{t}.keras")) for t in range(tohum_son)]
    return r


def secim_yaz(dis, adaylar, depo, args, ayar):
    top = args.asama2_aday or ayar["secim"]["egitim_asama2_aday"]
    tablo = asama2_secim(depo, dis, adaylar, top)
    metin = json.dumps({"dis_tur": dis, "secilen": tablo[0]["aday"], "adaylar": tablo,
                        "kural": "ort. dogrulama Macro-F1 (parca); esitlikte dusuk gecikme"}, indent=1, ensure_ascii=False)
    yol = depo.dizin / f"secim_dis{dis}.json"
    if not yol.exists() or yol.read_text(encoding="utf-8") != metin:     # aynıysa dokunma (git gürültüsü olmasın)
        yol.write_text(metin, encoding="utf-8")
        print(f"dış tur {dis}: seçilen {tablo[0]['aday']} (ort. doğrulama F1 {tablo[0]['ort_val_f1']:.4f})", flush=True)


def tum_adaylar(ayar):
    """İzgaradaki 96 adayın tümü (ayarlar.toml [izgara])."""
    iz = ayar["izgara"]
    return [f"{t}_b{b}_h{h}_d{d}_w{w}" for t in iz["oznitelik_turu"] for b in iz["mel_bant"]
            for h in iz["cerceve_kaydirma_ms"] for d in iz["model_derinlik"] for w in iz["model_genislik"]]


def butce_disi_adaylar(ayar, adaylar):
    return sorted(set(tum_adaylar(ayar)) - {a for a, _, _ in adaylar})


def ref_is(etiket, dis, aday, tohum, epoch, epoch2, args, depo):
    """Referans aşama 3 işi: anahtar R<etiket>|..., model modeller_referans/ altına."""
    j = is_olustur(3, dis, 0, aday, tohum, args, sabit_epoch=epoch, sabit_epoch2=epoch2,
                   model_yolu=str(depo.dizin / "modeller_referans" / f"ref{etiket}_dis{dis}_{aday}_t{tohum}.keras"))
    j["anahtar"] = anahtar(f"R{etiket}", dis, 0, aday, tohum)
    j["asama"] = f"R{etiket}"
    return j


def _ic_kayitlar(depo, dis, aday):
    return [depo.kayit[anahtar(2 if i > 1 else 1, dis, i, aday, 0)] for i in range(1, 5)]


def _epoch_ef(kayitlar):
    e = round(statistics.median(r["en_iyi_epoch"] for r in kayitlar))
    f = round(statistics.median(r["ev2_F"] for r in kayitlar)) if all("ev2_F" in r for r in kayitlar) else None
    return e, f


def ref_b_isleri(dis, depo, args, ayar):
    aday = ayar["secim"]["referans_b"]
    r = {1: [is_olustur(1, dis, 1, aday, 0, args)] + [is_olustur(2, dis, i, aday, 0, args) for i in (2, 3, 4)]}
    if _tamam(r[1], depo):
        e, f = _epoch_ef(_ic_kayitlar(depo, dis, aday))
        r[3] = [ref_is("b", dis, aday, t, e, f, args, depo) for t in range(args.tohum_son or ayar["secim"]["egitim_tohum_sayisi_son"])]
    return r


def ref_a_isleri(dis, adaylar, depo, args, ayar):
    """1: 96 adayın aşama 1'i (ana koşuyla paylaşılan anahtarlar; bütçe dışı 12 ek), 2: ilk N, 3: seçilen aday."""
    top = args.asama2_aday or ayar["secim"]["egitim_asama2_aday"]
    tum = tum_adaylar(ayar)
    r = {1: [is_olustur(1, dis, 1, a, 0, args) for a in tum]}
    if not _tamam(r[1], depo):
        return r, None
    sira = sorted(tum, key=lambda a: (-depo.kayit[anahtar(1, dis, 1, a, 0)]["val_f1_parca"],
                                      depo.kayit[anahtar(1, dis, 1, a, 0)]["val_kayip"], a))[:top]
    r[2] = [is_olustur(2, dis, i, a, 0, args) for a in sira for i in (2, 3, 4)]
    if not _tamam(r[2], depo):
        return r, None
    tablo = []
    for a in sira:
        rs = _ic_kayitlar(depo, dis, a)
        tablo.append({"aday": a, "ort_val_f1": statistics.mean(x["val_f1_parca"] for x in rs),
                      "ic_f1": [x["val_f1_parca"] for x in rs], "en_iyi_epoch": [x["en_iyi_epoch"] for x in rs],
                      **({"ev2_F": [x["ev2_F"] for x in rs]} if all("ev2_F" in x for x in rs) else {})})
    tablo.sort(key=lambda t: (-round(t["ort_val_f1"], 4), t["aday"]))     # yalnız doğruluk; eşitlikte ad
    secilen = tablo[0]["aday"]
    e, f = _epoch_ef(_ic_kayitlar(depo, dis, secilen))
    r[3] = [ref_is("a", dis, secilen, t, e, f, args, depo) for t in range(args.tohum_son or ayar["secim"]["egitim_tohum_sayisi_son"])]
    return r, {"dis_tur": dis, "secilen": secilen, "adaylar": tablo,
               "kural": "96 adayin tumu icinden yalniz ort. dogrulama Macro-F1 (parca); butce dikkate alinmaz",
               "butce_disi_aday_sayisi": len(butce_disi_adaylar(ayar, adaylar))}


def referans_isle(dis, adaylar, depo, takip, args, ayar):
    """Döner (hata, başka makinede sürenler, bu çağrıda bitirilen iş); dış tur için referans (b) ve/veya (a)."""
    hata = bekle = yapilan = 0

    def adim(isler, etiket):
        nonlocal hata, bekle, yapilan
        h, b, y = calistir(isler, depo, takip, args, etiket)
        hata, bekle, yapilan = hata + h, bekle + b, yapilan + y
        return not (h or b)

    if args.referans in ("b", "hepsi"):
        depo.yenile()
        if not adim(ref_b_isleri(dis, depo, args, ayar)[1], f"dış{dis} ref-b iç turlar"):
            return hata, bekle, yapilan
        depo.yenile()
        adim(ref_b_isleri(dis, depo, args, ayar)[3], f"dış{dis} ref-b aşama3")
    if args.referans in ("a", "hepsi"):
        while True:
            depo.yenile()
            r, secim = ref_a_isleri(dis, adaylar, depo, args, ayar)
            asama = max(k for k in r if k in (1, 2))
            if secim is not None:
                break
            if not adim(r[asama], f"dış{dis} ref-a aşama{asama}"):
                return hata, bekle, yapilan
        yol = depo.dizin / f"secim_dis{dis}_refa.json"
        metin = json.dumps(secim, indent=1, ensure_ascii=False)
        if not yol.exists() or yol.read_text(encoding="utf-8") != metin:
            yol.write_text(metin, encoding="utf-8")
            print(f"dış tur {dis}: ref-a seçilen {secim['secilen']} (ort. doğrulama F1 {secim['adaylar'][0]['ort_val_f1']:.4f})", flush=True)
        adim(r[3], f"dış{dis} ref-a aşama3 ({secim['secilen']})")
    return hata, bekle, yapilan


def dis_tur_isle(dis, adaylar, depo, takip, args, ayar):
    """Döner (hata, başka makinede sürenler, bu çağrıda bitirilen iş). Başka makinenin işlerini
    beklemek gerekiyorsa o aşamada durur; çağıran sonra tekrar dener."""
    hata = bekle = yapilan = 0

    def adim(isler, etiket):
        nonlocal hata, bekle, yapilan
        h, b, y = calistir(isler, depo, takip, args, etiket)
        hata += h
        bekle += b
        yapilan += y
        return not (h or b)

    depo.yenile()
    if args.asama in ("1", "hepsi"):
        if not adim(asama_isleri(dis, adaylar, depo, args, ayar)[1], f"dış{dis} aşama1"):
            return hata, bekle, yapilan
    if args.asama in ("2", "hepsi"):
        # Aşama 1 sıralaması koşu sırasında değişebilir (başka makineden gelen daha eski bir kopya
        # kayıt geçerli sayılınca ilk N'e yeni aday girer). Seçimi yazmadan önce listeyi yeniden
        # kurup yeni işler varsa onları da koş; yoksa asama2_secim KeyError ile çöker.
        while True:
            depo.yenile()
            r = asama_isleri(dis, adaylar, depo, args, ayar)
            if 2 not in r:
                sys.exit(f"dış tur {dis}: aşama 1 tamamlanmamış")
            if not adim(r[2], f"dış{dis} aşama2"):
                return hata, bekle, yapilan
            depo.yenile()
            r = asama_isleri(dis, adaylar, depo, args, ayar)
            if 2 in r and _tamam(r[2], depo):
                break
            print(f"dış tur {dis}: aşama 1 sıralaması değişti, aşama 2'ye yeni iş eklendi", flush=True)
        secim_yaz(dis, adaylar, depo, args, ayar)
    if args.asama in ("3", "hepsi"):
        depo.yenile()
        r = asama_isleri(dis, adaylar, depo, args, ayar)
        if 3 not in r:
            sys.exit(f"dış tur {dis}: önce aşama 2 (secim_dis{dis}.json yok)")
        adim(r[3], f"dış{dis} aşama3 ({r[3][0]['aday']}, {r[3][0]['sabit_epoch']}"
                  f"{'+' + str(r[3][0]['sabit_epoch2']) if r[3][0].get('sabit_epoch2') else ''} epoch)")
    return hata, bekle, yapilan


def durum(adaylar, depo, takip, args, ayar):
    depo.yenile()
    takip.yenile()
    print(f"makine: {depo.makine} | talep geçerliliği {takip.sure // 60:.0f} dk | sonuç dosyaları: "
          f"{', '.join(sorted(p.name for p in depo.dizin.glob('sonuclar*.jsonl')))}")
    print(f"{'dış':>3} {'aşama':>5} {'toplam':>6} {'bitti':>5} {'çalışıyor':>9} {'sahipsiz':>8} {'bekliyor':>8}   notlar")
    ayrinti = []
    for dis in range(1, 6):
        r = asama_isleri(dis, adaylar, depo, args, ayar)
        for asama in (1, 2, 3):
            if asama not in r:
                print(f"{dis:>3} {asama:>5} {'-':>6} {'':>5} {'':>9} {'':>8} {'':>8}   (önceki aşama bitmedi)")
                continue
            say = collections.Counter()
            for i in r[asama]:
                a = i["anahtar"]
                if a in depo.kayit:
                    say["bitti"] += 1
                    continue
                d = takip.durum(a)
                if d is None:
                    say["bekliyor"] += 1
                elif d[0] == "canli":
                    say["calisiyor"] += 1
                    ayrinti.append((d[1], a, f"çalışıyor, {d[2]:.0f} dk önce alındı"))
                else:
                    say["sahipsiz"] += 1
                    if d[3] != "bırakıldı":     # bırakılan iş olağan (Ctrl+C, hata); yalnız nabzı kesilenleri listele
                        ayrinti.append((d[1], a, f"SAHİPSİZ ({d[3]}), {d[2]:.0f} dk önce"))
            kisi = collections.Counter(m for m, a, t in ayrinti if t.startswith("çalışıyor") and a.split("|")[:2] == [str(asama), str(dis)])
            not_ = ", ".join(f"{m}:{k}" for m, k in kisi.items())
            print(f"{dis:>3} {asama:>5} {len(r[asama]):>6} {say['bitti']:>5} {say['calisiyor']:>9} {say['sahipsiz']:>8} {say['bekliyor']:>8}   {not_}")
    if ayrinti:
        print("\nalınmış ve bitmemiş işler:")
        for m, a, t in sorted(ayrinti):
            print(f"  {m:<14} {a}  {t}")
    kisi = collections.Counter(r.get("makine", "(eski kayıt)") for r in depo.kayit.values())
    print("\nmakine başına biten iş:", dict(kisi))
    print("not: talep sistemi öncesi başlayan bir süreç hâlâ koşuyorsa onun işleri 'bekliyor' görünür.")


def birak(depo, takip, adaylar, args, ayar):
    """Bu makinenin sonucu olmayan bütün açık taleplerini bırakır (iş türünden bağımsız: ana koşu,
    referans a/b, doğrulama). İş listesi kurmak yerine talep kaydına bakılır."""
    n = takip.birak_acik(depo.kayit)
    print(f"{n} talep bırakıldı ({depo.makine})")


def liste(adaylar, ayar, depo, args):
    top = args.asama2_aday or ayar["secim"]["egitim_asama2_aday"]
    gozlem = [r["egitim_sure_s"] for r in depo.kayit.values() if "egitim_sure_s" in r]
    ort_mac = statistics.mean(m for _, _, m in adaylar)
    t_ort = REF_SURE_S * max(0.35 + 0.65 * ort_mac / REF_MAC, 0.35)
    print(f"bütçedeki aday: {len(adaylar)}; ortalama tahmini eğitim {t_ort / 60:.1f} dk (gözlenen iş: {len(gozlem)})")
    a1, a2, a3 = len(adaylar), top * 3, args.tohum_son or ayar["secim"]["egitim_tohum_sayisi_son"]
    for ad, n in (("aşama 1", a1), ("aşama 2", a2), ("aşama 3", a3)):
        print(f"  {ad}: dış tur başına {n} iş, 5 tur {5 * n} iş, ~{5 * n * t_ort / 3600:.1f} saat (işçi 1)")
    print(f"  toplam ~{5 * (a1 + a2 + a3) * t_ort / 3600:.0f} saat; yapılmış kayıt {len(depo.kayit)}")
    n_dis = len(butce_disi_adaylar(ayar, adaylar))
    print(f"referans (b): dış tur başına 1 + 3 iç tur + {a3} aşama 3 = {4 + a3} iş (anahtarlar ana koşuyla paylaşılırsa daha az)")
    print(f"referans (a): dış tur başına {n_dis} bütçe dışı aşama 1 + ilk {top} aday x 3 iç tur (ana ile örtüşen yok sayılır) "
          f"+ {a3} aşama 3 (yaklaşık {n_dis + top * 3 + a3} iş üst sınır)")


def rapor(depo, adaylar):
    gec = {a: g for a, g, _ in adaylar}
    secilen, testler = {}, collections.defaultdict(list)
    for dis in range(1, 6):
        yol = depo.dizin / f"secim_dis{dis}.json"
        if yol.exists():
            secilen[dis] = json.loads(yol.read_text(encoding="utf-8"))["secilen"]
    for r in depo.kayit.values():
        if r.get("asama") == 3:
            testler[r["dis_tur"]].append(r)
    print("dış tur | seçilen model | test Macro-F1 (klip) ort ± std | test başarı (klip)")
    f1_tum = []
    for dis in sorted(secilen):
        rs = testler.get(dis, [])
        if rs:
            f = [r["test_f1_klip"] for r in rs]
            f1_tum += f
            std = statistics.pstdev(f) if len(f) > 1 else 0.0
            print(f"{dis} | {secilen[dis]} | {statistics.mean(f):.4f} ± {std:.4f} | {statistics.mean(r['test_basari_klip'] for r in rs):.4f}")
        else:
            print(f"{dis} | {secilen[dis]} | (son eğitim yok)")
    if secilen:
        sayim = collections.Counter(secilen.values())
        en = max(sayim.items(), key=lambda kv: (kv[1], -gec[kv[0]]))
        print(f"\nK-9 (en sık seçilen; eşitlikte düşük gecikme): {en[0]} ({en[1]}/{len(secilen)} dış tur)")
        print("seçim dağılımı:", dict(sayim))
    if f1_tum:
        print(f"tüm dış turlar test Macro-F1 (klip): ort {statistics.mean(f1_tum):.4f}, n={len(f1_tum)}")


def son_model_isleri(args, ayar):
    """Karta gidecek son yapılandırma (K-9): 5 fold'un tamamı, doğrulamasız, test yok, 3 tohum.
    Aday ve epoch'lar ayarlar.toml [secim] son_model_v2 / son_model_epoch_v2 / son_model_epoch2_v2'den
    (yalnız tarif v2). dis_test = 0: hiçbir fold test için ayrılmaz (sızıntı kapıları geçerli kalır)."""
    sec = ayar["secim"]
    assert ayarlar.tarif_isi_alanlari(ayar), "son model yalnız tarif v2 için tanımlı"
    aday, e, f = sec["son_model_v2"], int(sec["son_model_epoch_v2"]), int(sec["son_model_epoch2_v2"])
    tohum_son = args.tohum_son or sec["egitim_tohum_sayisi_son"]
    isler = []
    for t in range(tohum_son):
        is_ = {"anahtar": anahtar("S", 0, 0, aday, t), "asama": "S", "dis_tur": 0, "ic_tur": 0,
               "aday": aday, "tohum": t, "dis_test": 0, "egitim_foldlari": [1, 2, 3, 4, 5], "val_fold": None,
               "test_fold": None, "max_epoch": args.max_epoch, "sabit_epoch": e,
               "model_yolu": str(pathlib.Path(ayarlar.sonuc_dizini(ayar, "egitim")) / "modeller_son" / f"son_{aday}_t{t}.keras")}
        is_.update(ayarlar.tarif_isi_alanlari(ayar))
        is_["sabit_epoch2"] = f
        isler.append(is_)
    return isler


def oncelik_dusur():
    """Kendi önceliğini 'normalin altı' yapar (CLAUDE.md sabit kuralı). İşçi süreçleri (spawn)
    önceliği oluşturulurken ana süreçten devralır; bu yüzden havuz kurulmadan önce çağrılır."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes
            k = ctypes.WinDLL("kernel32", use_last_error=True)
            k.GetCurrentProcess.restype = wintypes.HANDLE
            k.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            if not k.SetPriorityClass(k.GetCurrentProcess(), 0x4000):
                raise OSError(ctypes.get_last_error(), "SetPriorityClass")
        else:
            os.nice(5)
    except Exception as e:  # öncelik düşürülemese de eğitim durmamalı
        print(f"[uyarı] öncelik düşürülemedi: {e}", flush=True)


def main():
    oncelik_dusur()
    ap = argparse.ArgumentParser()
    ap.add_argument("--dis-tur", type=int, nargs="+", choices=range(1, 6), default=list(range(1, 6)))
    ap.add_argument("--asama", choices=["1", "2", "3", "hepsi"], default="hepsi")
    ap.add_argument("--isci", type=int, default=1)
    ap.add_argument("--referans", choices=["b", "a", "hepsi"],
                    help="ana koşu yerine referans sistemleri koş: b = sabit aday (mfcc_b40_h20_d4_w64), "
                         "a = bütçe farkındalıksız 96 aday (ana koşuyla iş paylaşır)")
    ap.add_argument("--son-model", action="store_true",
                    help="karta gidecek son yapılandırmayı 5 fold'un tamamıyla 3 tohumla eğit ([secim] son_model_v2)")
    ap.add_argument("--liste", action="store_true")
    ap.add_argument("--rapor", action="store_true")
    ap.add_argument("--duman", action="store_true")
    ap.add_argument("--dizin")
    ap.add_argument("--max-epoch", type=int, default=100)
    ap.add_argument("--asama2-aday", type=int)
    ap.add_argument("--tohum-son", type=int)
    ap.add_argument("--makine", help="makine adı (vars. EGITIM_MAKINE ortam değişkeni ya da bilgisayar adı)")
    ap.add_argument("--talep-sure-dk", type=int, default=gorev_takip.TALEP_SURE_DK)
    ap.add_argument("--durum", action="store_true", help="iş tablosu: bitti / çalışıyor / sahipsiz / bekliyor")
    ap.add_argument("--birak", action="store_true", help="bu makinenin canlı taleplerini bırak")
    ap.add_argument("--senkron", action="store_true", help="kendi dosyalarını commit'le, çek, it, çık")
    ap.add_argument("--oto-senkron", type=int, nargs="?", const=5, default=5, metavar="DK",
                    help="eğitim sırasında her DK dakikada git eşitle + nabız (vars. 5, açık)")
    ap.add_argument("--senkron-yok", action="store_true", help="otomatik git eşitlemesini kapat (tek makine)")
    ap.add_argument("--atomik-talep-yok", action="store_true",
                    help="uzaktaki atomik iş talebini kapat (yalnız eski jsonl talepleri; çift iş riski)")
    ap.add_argument("--bekle", type=int, nargs="?", const=10, default=10, metavar="DK",
                    help="işler başka makinede bitene kadar DK dakikada bir yokla (vars. 10, açık)")
    ap.add_argument("--bekleme-yok", action="store_true", help="başka makinedeki işleri bekleme, çık")
    args = ap.parse_args()

    if args.senkron_yok or args.duman or args.oto_senkron <= 0:
        args.oto_senkron = 0
    if args.bekleme_yok or args.bekle <= 0:
        args.bekle = 0
    ayar = ayarlar.yukle()
    adaylar = butcedeki_adaylar(ayar)
    if args.duman:
        adaylar = sorted(adaylar, key=lambda a: a[2])[:4]
        args.max_epoch, args.asama2_aday, args.tohum_son = 2, 2, 2
        args.dizin = args.dizin or str(KOK / "deney" / "egitim_duman")
    makine = gorev_takip.makine_adi(args.makine)
    args.ayar = ayar
    depo = Depo(args.dizin or ayarlar.sonuc_dizini(ayar, "egitim"), makine)
    takip = gorev_takip.Takip(depo.dizin, makine, gorev_takip.gecerlilik_dk(args.oto_senkron, args.talep_sure_dk))
    if args.liste:
        return liste(adaylar, ayar, depo, args)
    if args.rapor:
        return rapor(depo, adaylar)
    if args.durum:
        return durum(adaylar, depo, takip, args, ayar)
    if args.birak:
        return birak(depo, takip, adaylar, args, ayar)
    if args.senkron:
        print(f"[senkron] {gorev_takip.git_senkron(depo.dizin, makine, KOK)}")
        return
    on_kontrol(adaylar)
    gorev_takip.kapanisi_yakala(takip.acil_birak)
    if not (args.senkron_yok or args.atomik_talep_yok or args.duman):
        takip.atomik_ac(KOK, bayat_dk=gorev_takip.gecerlilik_dk(args.oto_senkron, args.talep_sure_dk))
        print("[atomik talep] açık: iş, uzakta (origin) atomik olarak alınır", flush=True)
    if args.oto_senkron:
        nabiz = gorev_takip.Nabiz(takip, args.oto_senkron, lambda: senkron(depo, takip, args, zorla=True))
        nabiz.start()
        print(f"[nabız] her {args.oto_senkron} dk; bu makine durursa işleri "
              f"{gorev_takip.gecerlilik_dk(args.oto_senkron)} dk içinde başka makineye geçer", flush=True)
    else:
        print("[uyarı] otomatik eşitleme kapalı: talepler diğer makinelere gitmez, yarım kalan işler devredilemez", flush=True)
    if args.son_model:
        h, b, y = calistir(son_model_isleri(args, ayar), depo, takip, args, "son model")
        print(f"[son model] bu çağrıda {y} iş bitti, {b} iş başka makinede, {h} hata", flush=True)
        if h:
            sys.exit(f"{h} iş hatayla bitti; aynı komutu tekrar çalıştırınca yalnız onlar yinelenir")
        return
    hata = 0
    while True:
        yapilan = bekle = 0
        for dis in args.dis_tur:
            isle = referans_isle if args.referans else dis_tur_isle
            h, b, y = isle(dis, adaylar, depo, takip, args, ayar)
            hata += h
            bekle += b
            yapilan += y
            if h:                       # hata varsa diğer dış turlara geçme
                break
        if hata or (not yapilan and not bekle):
            break
        if not yapilan:                 # yalnız başkalarını bekliyoruz
            if not args.bekle:
                print(f"{bekle} iş başka makinelerde sürüyor; bitince tekrar çalıştır (--bekleme-yok verildi).")
                break
            print(f"{bekle} iş başka makinelerde sürüyor; {args.bekle} dk sonra yoklanacak.", flush=True)
            time.sleep(args.bekle * 60)
            senkron(depo, takip, args, zorla=bool(args.oto_senkron))
    if hata:
        sys.exit(f"{hata} iş hatayla bitti; sonuclar_{makine}.jsonl'a bakın, aynı komutu tekrar çalıştırınca yalnız onlar yinelenir")


if __name__ == "__main__":
    main()
