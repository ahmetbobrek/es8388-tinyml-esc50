"""Tarif v2 doğrulama deneyi (deney/ayarlar.toml [egitim_tarifi]).

30 iş: 3 aday x 5 dış tur x 2 tohum, iç tur 1. Her iş Evre 1'i (v1 tarifi) eğitir, sonra geri yüklenmiş
ağırlıklardan her aday hızla Evre 2'yi koşar. YALNIZCA doğrulama fold'u kullanılır; test fold'u hiç yüklenmez
(egitim_cekirdek.py bunu assert eder). Çok makine / git eşitleme / devam etme egitim_calistir.py ile aynıdır;
sonuçlar deney/tarif_dogrulama/ altına yazılır.

Kullanım (kök klasörden):
    .\\.venv\\Scripts\\python.exe egitim\\tarif_dogrulama.py --liste
    .\\.venv\\Scripts\\python.exe egitim\\tarif_dogrulama.py            # işleri koş (--isci N paralel)
    .\\.venv\\Scripts\\python.exe egitim\\tarif_dogrulama.py --durum
    .\\.venv\\Scripts\\python.exe egitim\\tarif_dogrulama.py --rapor    # kabul ölçütü (karar verir, ayar dosyasını değiştirmez)
    .\\.venv\\Scripts\\python.exe egitim\\tarif_dogrulama.py --duman    # 1 küçük iş, deney/tarif_dogrulama_duman/
Seçenekler egitim_calistir.py ile aynıdır (--makine, --senkron, --senkron-yok, --bekle, --bekleme-yok, --birak).
"""
import argparse
import collections
import json
import pathlib
import statistics
import sys
import time

KOK = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ayarlar  # noqa: E402
import egitim_calistir as ec  # noqa: E402
import gorev_takip  # noqa: E402


def isler(ayar, args):
    t = ayar["egitim_tarifi"]
    ic = t["ev2_dogrulama_ic_tur"]
    r = []
    for dis in range(1, 6):
        egitim, val = ec.ic_tur(dis, ic)
        for aday in t["ev2_dogrulama_aday"]:
            for tohum in t["ev2_dogrulama_tohum"]:
                r.append({"anahtar": f"V|{dis}|{ic}|{aday}|{tohum}", "asama": "V", "dis_tur": dis, "ic_tur": ic,
                          "aday": aday, "tohum": tohum, "dis_test": dis, "egitim_foldlari": egitim,
                          "val_fold": val, "test_fold": None, "max_epoch": args.max_epoch,
                          "sabit_epoch": None, "model_yolu": None,
                          "ev2_lr_listesi": list(t["ev2_aday_lr"]), "ev2_sabir": t["ev2_sabir"],
                          "ev2_max_epoch": t["ev2_max_epoch"]})
    if args.duman:
        r = r[:1]
        r[0]["max_epoch"] = 2
        r[0]["ev2_max_epoch"] = 2
    return r


def rapor(depo, ayar, js):
    t = ayar["egitim_tarifi"]
    depo.yenile()
    kayit = [depo.kayit[i["anahtar"]] for i in js if i["anahtar"] in depo.kayit]
    print(f"biten iş: {len(kayit)}/{len(js)}")
    if not kayit:
        return
    lrler = [f"{lr:g}" for lr in t["ev2_aday_lr"]]
    # Eşlenik kazanç (puan) = Evre 2 sonrası - Evre 1 sonrası doğrulama parça Macro-F1
    kazanc = {lr: [(r["dis_tur"], r["aday"], r["tohum"], 100 * (r["ev2"][lr]["val_f1_parca"] - r["val_f1_parca"]))
                   for r in kayit] for lr in lrler}
    print(f"\nEvre 1 (v1) doğrulama parça F1 ortalaması: {100 * statistics.mean(r['val_f1_parca'] for r in kayit):.2f}")
    print(f"{'hız':>8} {'ort. F1':>8} {'ort. kazanç':>12} {'kazancı>0':>10} {'medyan F':>9} {'ort. F':>7}")
    ort = {}
    for lr in lrler:
        f1 = statistics.mean(100 * r["ev2"][lr]["val_f1_parca"] for r in kayit)
        k = [x[3] for x in kazanc[lr]]
        ort[lr] = f1
        print(f"{lr:>8} {f1:8.2f} {statistics.mean(k):+12.2f} {sum(v > 0 for v in k):>5}/{len(k):<4} "
              f"{statistics.median(r['ev2'][lr]['F'] for r in kayit):9.1f} {statistics.mean(r['ev2'][lr]['F'] for r in kayit):7.2f}")
    # Hız seçimi: en yüksek ortalama F1; fark < 0,5 puansa varsayılan hız
    en = max(lrler, key=lambda lr: ort[lr])
    var = f"{t['ev2_lr_varsayilan']:g}"
    secilen = var if ort[en] - ort[var] < 0.5 else en
    print(f"\nseçilen hız: {secilen} (en iyi {en}; varsayılana fark {ort[en] - ort[var]:+.2f} puan)")
    k = kazanc[secilen]
    ort_k = statistics.mean(x[3] for x in k)
    poz = sum(x[3] > 0 for x in k)
    dis_ort = {d: statistics.mean(x[3] for x in k if x[0] == d) for d in sorted({x[0] for x in k})}
    aday_ort = {a: statistics.mean(x[3] for x in k if x[1] == a) for a in sorted({x[1] for x in k})}
    print("dış tur başına ort. kazanç:", {d: round(v, 2) for d, v in dis_ort.items()})
    print("aday başına ort. kazanç:", {a: round(v, 2) for a, v in aday_ort.items()})
    tam = len(kayit) == t["ev2_kabul_toplam_cift"]
    olcut = [
        (f"ort. kazanç >= {t['ev2_kabul_min_kazanc_puan']:+.1f} puan", ort_k >= t["ev2_kabul_min_kazanc_puan"], f"{ort_k:+.2f}"),
        (f"pozitif çift >= {t['ev2_kabul_min_pozitif_cift']}/{t['ev2_kabul_toplam_cift']}", poz >= t["ev2_kabul_min_pozitif_cift"], f"{poz}/{len(k)}"),
        ("hiçbir dış turda ort. kazanç < 0", all(v >= 0 for v in dis_ort.values()), "en düşük " + f"{min(dis_ort.values()):+.2f}"),
    ]
    print("\nKABUL ÖLÇÜTÜ")
    for ad, ok, deger in olcut:
        print(f"  [{'x' if ok else ' '}] {ad}  ({deger})")
    if not tam:
        print(f"\nKARAR VERİLEMEZ: {len(kayit)}/{t['ev2_kabul_toplam_cift']} iş bitti.")
    else:
        print("\nSONUÇ:", "KABUL -> tarif_surumu = \"v2\", ev2_secilen_lr = " + secilen if all(o[1] for o in olcut)
              else "RET -> v1 aynen kalır, bulgu sınırlılık olarak yazılır")
        print("(ayarlar.toml'u bu betik değiştirmez; sonucu ve gerekçeyi elle işleyin.)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--isci", type=int, default=1)
    ap.add_argument("--liste", action="store_true")
    ap.add_argument("--rapor", action="store_true")
    ap.add_argument("--durum", action="store_true")
    ap.add_argument("--duman", action="store_true")
    ap.add_argument("--max-epoch", type=int, default=100)
    ap.add_argument("--makine")
    ap.add_argument("--talep-sure-dk", type=int, default=gorev_takip.TALEP_SURE_DK)
    ap.add_argument("--birak", action="store_true")
    ap.add_argument("--senkron", action="store_true")
    ap.add_argument("--oto-senkron", type=int, nargs="?", const=5, default=5, metavar="DK")
    ap.add_argument("--senkron-yok", action="store_true")
    ap.add_argument("--bekle", type=int, nargs="?", const=10, default=10, metavar="DK")
    ap.add_argument("--bekleme-yok", action="store_true")
    args = ap.parse_args()
    if args.senkron_yok or args.duman or args.oto_senkron <= 0:
        args.oto_senkron = 0
    if args.bekleme_yok or args.bekle <= 0:
        args.bekle = 0

    ayar = ayarlar.yukle()
    js = isler(ayar, args)
    dizin = KOK / "deney" / ("tarif_dogrulama_duman" if args.duman else "tarif_dogrulama")
    makine = gorev_takip.makine_adi(args.makine)
    depo = ec.Depo(dizin, makine)
    takip = gorev_takip.Takip(depo.dizin, makine, gorev_takip.gecerlilik_dk(args.oto_senkron, args.talep_sure_dk))
    if args.liste:
        say = collections.Counter(i["aday"] for i in js)
        print(f"{len(js)} iş (yapılmış {sum(i['anahtar'] in depo.kayit for i in js)}); aday başına {dict(say)}")
        print(f"Evre 2 hızları {ayar['egitim_tarifi']['ev2_aday_lr']}; tahmini ~{len(js) * 8 / 60:.1f} saat (işçi 1, kaba tahmin)")
        return
    if args.rapor:
        return rapor(depo, ayar, js)
    if args.durum:
        depo.yenile()
        takip.yenile()
        bitti = sum(i["anahtar"] in depo.kayit for i in js)
        canli = [(takip.durum(i["anahtar"]), i["anahtar"]) for i in js if i["anahtar"] not in depo.kayit]
        canli = [(d[1], a) for d, a in canli if d and d[0] == "canli"]
        print(f"bitti {bitti}/{len(js)}; çalışıyor {len(canli)}: {canli}")
        return
    if args.birak:
        print(f"{takip.birak_hepsi([i['anahtar'] for i in js if i['anahtar'] not in depo.kayit], her_kosu=True)} talep bırakıldı")
        return
    if args.senkron:
        print(f"[senkron] {gorev_takip.git_senkron(depo.dizin, makine, KOK)}")
        return
    ec.on_kontrol([(i["aday"], 0, 0) for i in js])
    gorev_takip.kapanisi_yakala(takip.acil_birak)
    if args.oto_senkron:
        gorev_takip.Nabiz(takip, args.oto_senkron, lambda: ec.senkron(depo, takip, args, zorla=True)).start()
    hata = 0
    while True:
        h, b, y = ec.calistir(js, depo, takip, args, "tarif-dogrulama")
        hata += h
        if hata or (not y and not b):
            break
        if not y:
            if not args.bekle:
                print(f"{b} iş başka makinelerde sürüyor; bitince tekrar çalıştır.")
                break
            print(f"{b} iş başka makinelerde sürüyor; {args.bekle} dk sonra yoklanacak.", flush=True)
            time.sleep(args.bekle * 60)
            ec.senkron(depo, takip, args, zorla=bool(args.oto_senkron))
    if hata:
        sys.exit(f"{hata} iş hatayla bitti; sonuclar_{makine}.jsonl'a bakın, komutu tekrar çalıştırın")
    print("bitti. Karar için: --rapor")


if __name__ == "__main__":
    main()
