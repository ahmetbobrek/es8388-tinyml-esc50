"""Raporlama: tüm tablolar ve ort. ± std ham sonuç dosyalarından üretilir (elle hesap yok).

Kaynaklar (v1: deney/egitim|ptq|qat, v2: deney/egitim_v2|ptq_v2|qat_v2, doğrulama: deney/tarif_dogrulama):
  egitim*/sonuclar*.jsonl   aşama 1-3 ve referans (Rb, Ra) kayıtları (aynı iş birden çok kez varsa en erken)
  egitim*/secim_dis*.json   dış tur seçimleri
  ptq*/ptq_sonuclar.jsonl, qat*/qat_sonuclar.jsonl

Bölümler: 1 ana koşu (aşama 3 test), 2 K-9 son model, 3 v1-v2 karşılaştırması, 4 PTQ, 5 QAT ve QAT ölçütü,
6 referans sistemler (b, a), 7 tarif doğrulama deneyi.
± std: dış turlar arası örneklem std (ddof=1); her dış tur önce tohumlar üzerinden ortalanır. Biten iş sayısı
her tabloda "n" olarak görünür; eksik turlar tablolarda "(yok)" yazar ve genel ortalamaya girmez.

Kullanım (kök klasörden):
    .\\.venv\\Scripts\\python.exe egitim\\rapor.py                  # ekrana
    .\\.venv\\Scripts\\python.exe egitim\\rapor.py --yaz            # deney/rapor.md'ye de yazar
    .\\.venv\\Scripts\\python.exe egitim\\rapor.py --surum v2       # yalnız v2 (v1 | v2 | ikisi)
"""
import argparse
import collections
import contextlib
import glob
import io
import json
import pathlib
import statistics
import sys

KOK = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ayarlar  # noqa: E402

DENEY = KOK / "deney"
DIS = range(1, 6)


# ---------------------------------------------------------------- yükleme

def dizinler(surum):
    ek = "" if surum == "v1" else f"_{surum}"
    return DENEY / f"egitim{ek}", DENEY / f"ptq{ek}", DENEY / f"qat{ek}"


def jsonl(yol):
    r = []
    for s in pathlib.Path(yol).read_text(encoding="utf-8").splitlines() if pathlib.Path(yol).exists() else []:
        if s.strip():
            try:
                r.append(json.loads(s))
            except ValueError:      # yarım yazılmış satır
                pass
    return r


def egitim_kayitlari(dizin):
    """{anahtar: kayıt}; hatasız, aynı iş için en erken (tarih, makine)."""
    kayit = {}
    for yol in sorted(glob.glob(str(dizin / "sonuclar*.jsonl"))):
        for r in jsonl(yol):
            if r.get("hata"):
                continue
            a = r["anahtar"]
            if a not in kayit or (r.get("tarih", ""), r.get("makine", "")) < (kayit[a].get("tarih", ""), kayit[a].get("makine", "")):
                kayit[a] = r
    return kayit


def ort_std(x):
    x = list(x)
    if not x:
        return None, None
    return statistics.mean(x), (statistics.stdev(x) if len(x) > 1 else None)


def f(v, n=3):
    return "(yok)" if v is None else f"{v:.{n}f}"


def pm(x, n=3):
    m, s = ort_std(x)
    return "(yok)" if m is None else (f"{m:.{n}f}" if s is None else f"{m:.{n}f} ± {s:.{n}f}")


def tablo(baslik, satirlar, ust):
    """Markdown tablosu."""
    out = [f"| {' | '.join(ust)} |", f"| {' | '.join(['---'] + ['---:'] * (len(ust) - 1))} |"]
    out += [f"| {' | '.join(str(h) for h in s)} |" for s in satirlar]
    return [f"**{baslik}**", ""] + out + [""]


def h(n, ad):
    return [f"## {n}. {ad}", ""]


# ---------------------------------------------------------------- 1. ana koşu

def asama3(kayit, asama=3):
    t = collections.defaultdict(list)
    for r in kayit.values():
        if r.get("asama") == asama:
            t[r["dis_tur"]].append(r)
    return t


def tur_ozet(rs):
    """Dış tur için tohum ortalamaları."""
    return {k: statistics.mean(r[k] for r in rs) for k in ("test_f1_parca", "test_f1_klip", "test_basari_klip")}


def genel_satirlari(t, ek=None):
    """Dış tur satırları + genel ort ± std (dış turlar arası)."""
    sat, tur = [], {}
    for d in DIS:
        rs = t.get(d, [])
        if not rs:
            sat.append([d, "(yok)", 0, "", "", ""] + ([""] if ek else []))
            continue
        o = tur_ozet(rs)
        tur[d] = o
        adaylar = sorted({r["aday"] for r in rs})
        sat.append([d, ", ".join(adaylar), len(rs), pm([r["test_f1_parca"] for r in rs]),
                    pm([r["test_f1_klip"] for r in rs]), f(o["test_basari_klip"])])
    if tur:
        sat.append(["**genel**", f"{len(tur)} dış tur", sum(len(v) for v in t.values()),
                    "**" + pm([o["test_f1_parca"] for o in tur.values()]) + "**",
                    "**" + pm([o["test_f1_klip"] for o in tur.values()]) + "**",
                    "**" + f(statistics.mean(o["test_basari_klip"] for o in tur.values())) + "**"])
    return sat, tur


UST_ANA = ["Dış tur", "Model", "n", "Test F1 (parça)", "Test F1 (klip)", "Test başarı (klip)"]


def bolum_ana(surum, kayit, secim_dizin):
    o = h(1, f"Ana koşu, aşama 3 test sonuçları ({surum})")
    t = asama3(kayit)
    sat, _ = genel_satirlari(t)
    o += tablo("Test fold'u, 3 tohum ortalaması ± tohumlar arası std; genel satır dış turlar arası", sat, UST_ANA)
    sel = []
    for d in DIS:
        y = secim_dizin / f"secim_dis{d}.json"
        if y.exists():
            s = json.loads(y.read_text(encoding="utf-8"))
            a = s["adaylar"][0]
            ikinci = f"{a['ort_val_f1'] - s['adaylar'][1]['ort_val_f1']:+.4f}" if len(s["adaylar"]) > 1 else ""
            sel.append([d, s["secilen"], f(a["ort_val_f1"], 4), ikinci,
                        ", ".join(str(x) for x in a["en_iyi_epoch"]),
                        ", ".join(str(x) for x in a["ev2_F"]) if "ev2_F" in a else "-"])
    if sel:
        o += tablo("Aşama 2 seçimi (iç tur ortalaması)", sel,
                   ["Dış tur", "Seçilen", "Ort. doğrulama F1", "2. adaya fark", "E (iç turlar)", "F (iç turlar)"])
    return o


# ---------------------------------------------------------------- 2. K-9

def bolum_k9(surum, secim_dizin):
    o = h(2, f"K-9 son model ({surum})")
    secilen = {}
    for d in DIS:
        y = secim_dizin / f"secim_dis{d}.json"
        if y.exists():
            secilen[d] = json.loads(y.read_text(encoding="utf-8"))["secilen"]
    if not secilen:
        return o + ["(seçim dosyası yok)", ""]
    import egitim_calistir as ec
    ayar = ayarlar.yukle()
    gec = {a: g for a, g, _ in ec.butcedeki_adaylar(ayar)}
    sayim = collections.Counter(secilen.values())
    en = max(sayim.items(), key=lambda kv: (kv[1], -gec.get(kv[0], 1e9)))
    o += [f"Seçim dağılımı: {dict(sayim)} ({len(secilen)}/5 dış tur)."]
    esit = [a for a, n in sayim.items() if n == en[1]]
    o += [f"En sık seçilen: **{en[0]}** ({en[1]} dış tur)." +
          (f" Eşitlik ({', '.join(esit)}) kayıtlı kuralla (düşük uçtan uca gecikme) bozuldu: "
           + ", ".join(f"{a} {gec.get(a, float('nan')):.1f} ms" for a in esit) + "." if len(esit) > 1 else ""), ""]
    if len(secilen) < 5:
        o += ["_Uyarı: 5 dış turun tamamı bitmeden K-9 kesin değildir._", ""]
    return o


# ---------------------------------------------------------------- 3. v1-v2

def bolum_karsilastirma(k1, k2):
    o = h(3, "Tarif duyarlılığı: v1 ve v2 yan yana")
    t1, t2 = asama3(k1), asama3(k2)
    sat, fark_p, fark_k = [], [], []
    for d in DIS:
        if t1.get(d) and t2.get(d):
            a, b = tur_ozet(t1[d]), tur_ozet(t2[d])
            dp, dk = b["test_f1_parca"] - a["test_f1_parca"], b["test_f1_klip"] - a["test_f1_klip"]
            fark_p.append(dp)
            fark_k.append(dk)
            sat.append([d, t1[d][0]["aday"], t2[d][0]["aday"], f(a["test_f1_parca"]), f(b["test_f1_parca"]), f"{dp:+.3f}",
                        f(a["test_f1_klip"]), f(b["test_f1_klip"]), f"{dk:+.3f}"])
        else:
            sat.append([d, "", "", "(yok)", "(yok)", "", "(yok)", "(yok)", ""])
    o += tablo("Aşama 3 test F1, dış tur başına tohum ortalaması (v2 − v1)", sat,
               ["Dış tur", "v1 model", "v2 model", "v1 parça", "v2 parça", "fark", "v1 klip", "v2 klip", "fark "])
    if fark_p:
        o += [f"Eşlenik fark (dış turlar, n={len(fark_p)}): parça {pm(fark_p)}, klip {pm(fark_k)}.", ""]
    # aşama 1: Evre 2 kazancı (yalnız v2 kayıtlarında ev1_val_* var). Yalnız bütçedeki 84 aday:
    # referans (a)'nın bütçe dışı aşama 1 işleri aynı anahtar biçimini paylaşır ve buraya girmemeli.
    import egitim_calistir
    butce = {a for a, _, _ in egitim_calistir.butcedeki_adaylar(ayarlar.yukle())}
    sat = []
    for d in DIS:
        g = [100 * (r["val_f1_parca"] - r["ev1_val_f1_parca"]) for r in k2.values()
             if r.get("asama") == 1 and r["dis_tur"] == d and "ev1_val_f1_parca" in r and r["aday"] in butce]
        if g:
            sat.append([d, len(g), f"{statistics.mean(g):+.2f}", f"{statistics.median(g):+.2f}",
                        f"{sum(x > 0 for x in g)}/{len(g)}"])
    if sat:
        o += tablo("v2 aşama 1: Evre 2'nin doğrulama F1 kazancı (puan, aday başına)", sat,
                   ["Dış tur", "aday", "ort.", "medyan", "kazancı > 0"])
    return o


# ---------------------------------------------------------------- 4-5. PTQ ve QAT

def bolum_ptq(surum, ptq_dizin):
    o = h(4, f"PTQ, tam INT8 ({surum})")
    rs = jsonl(ptq_dizin / "ptq_sonuclar.jsonl")
    if not rs:
        return o + ["(PTQ sonucu yok)", ""], {}
    t = collections.defaultdict(list)
    for r in rs:
        t[r["dis_tur"]].append(r)
    sat, oran = [], {}
    for d in DIS:
        x = t.get(d)
        if not x:
            sat.append([d, "(yok)", 0, "", "", "", "", ""])
            continue
        m = {k: statistics.mean(r[k] for r in x) for k in ("fp32_f1_parca", "int8_f1_parca", "fp32_f1_klip", "int8_f1_klip", "karar_uyumu_parca")}
        oran[d] = (m["int8_f1_parca"] / m["fp32_f1_parca"], m["int8_f1_klip"] / m["fp32_f1_klip"])
        sat.append([d, x[0]["aday"], len(x), f"{m['fp32_f1_parca']:.4f}", f"{m['int8_f1_parca']:.4f}",
                    f"{m['fp32_f1_klip']:.4f}", f"{m['int8_f1_klip']:.4f}",
                    f"%{100 * oran[d][0]:.1f} / %{100 * oran[d][1]:.1f}"])
    o += tablo("Dış tur başına tohum ortalaması; oran = INT8/FP32 (parça / klip)", sat,
               ["Dış tur", "Model", "n", "FP32 parça", "INT8 parça", "FP32 klip", "INT8 klip", "INT8/FP32"])
    tur = {d: [r for r in rs if r["dis_tur"] == d] for d in t}
    g = lambda k: [statistics.mean(r[k] for r in v) for v in tur.values()]       # noqa: E731
    o += [f"Genel (dış turlar arası, {len(tur)} tur, {len(rs)} model): parça FP32 {pm(g('fp32_f1_parca'), 4)} → INT8 {pm(g('int8_f1_parca'), 4)}; "
          f"klip FP32 {pm(g('fp32_f1_klip'), 4)} → INT8 {pm(g('int8_f1_klip'), 4)}.",
          f"En kötü tek model farkı: parça {min(r['fark_f1_parca'] for r in rs):+.4f}, klip {min(r['fark_f1_klip'] for r in rs):+.4f}. "
          f"Model boyutu: {min(r['tflite_bayt'] for r in rs)}–{max(r['tflite_bayt'] for r in rs)} B.", ""]
    return o, oran


def bolum_qat(surum, qat_dizin, oran):
    o = h(5, f"QAT ölçütü ve QAT ({surum})")
    esik = ayarlar.yukle()["nicemleme"]["qat_esik_oran"]
    if oran:
        sat = [[d, f"%{100 * a:.1f}", f"%{100 * b:.1f}", "**QAT**" if min(a, b) < esik else "PTQ yeterli"]
               for d, (a, b) in sorted(oran.items())]
        o += tablo(f"Ölçüt: dış tur ort. INT8/FP32 < %{100 * esik:.0f} (parça veya klip) → QAT", sat,
                   ["Dış tur", "parça", "klip", "karar"])
    rs = jsonl(qat_dizin / "qat_sonuclar.jsonl")
    if not rs:
        return o + ["(QAT sonucu yok)", ""]
    t = collections.defaultdict(list)
    for r in rs:
        t[r["dis_tur"]].append(r)
    sat = []
    for d, x in sorted(t.items()):
        m = lambda k: statistics.mean(r[k] for r in x)      # noqa: E731
        sat.append([d, len(x), f"{m('fp32_f1_parca'):.3f} / {m('fp32_f1_klip'):.3f}",
                    f"{m('ptq_int8_f1_parca'):.3f} / {m('ptq_int8_f1_klip'):.3f}" if all("ptq_int8_f1_parca" in r for r in x) else "-",
                    f"{m('kontrol_fp32_f1_parca'):.3f} / {m('kontrol_fp32_f1_klip'):.3f}",
                    f"{m('kontrol_ptq_int8_f1_parca'):.3f} / {m('kontrol_ptq_int8_f1_klip'):.3f}",
                    f"{m('qat_int8_f1_parca'):.3f} / {m('qat_int8_f1_klip'):.3f}",
                    f"%{100 * m('oran_qat_kontrole_f1_parca'):.1f} / %{100 * m('oran_qat_kontrole_f1_klip'):.1f}"])
    o += tablo("QAT dış turları: F1 parça / klip (tohum ort.); kontrol = aynı ince ayar nicemlemesiz", sat,
               ["Dış tur", "n", "FP32", "PTQ INT8", "Kontrol FP32", "Kontrol PTQ", "QAT INT8", "QAT/kontrol"])
    return o


# ---------------------------------------------------------------- 6. referanslar

def bolum_referans(surum, kayit):
    o = h(6, f"Referans sistemler ({surum})")
    ana = asama3(kayit)
    tur = {"Önerilen yöntem": ana, "(b) sabit aday": asama3(kayit, "Rb"), "(a) bütçe farkındalıksız": asama3(kayit, "Ra")}
    if not tur["(b) sabit aday"] and not tur["(a) bütçe farkındalıksız"]:
        return o + ["(referans sonucu yok; `egitim_calistir.py --referans hepsi`)", ""]
    for ad, t in tur.items():
        sat, _ = genel_satirlari(t)
        o += tablo(ad, sat, UST_ANA)
    sat = []
    fark = {(ad, k): [] for ad in ("(b) sabit aday", "(a) bütçe farkındalıksız") for k in ("parca", "klip")}
    for d in DIS:
        satir = [d]
        for ad in ("(b) sabit aday", "(a) bütçe farkındalıksız"):
            if ana.get(d) and tur[ad].get(d):
                for k in ("parca", "klip"):
                    fark[(ad, k)].append(tur_ozet(ana[d])[f"test_f1_{k}"] - tur_ozet(tur[ad][d])[f"test_f1_{k}"])
                satir.append(f"{fark[(ad, 'parca')][-1]:+.3f} / {fark[(ad, 'klip')][-1]:+.3f}")
            else:
                satir.append("(yok)")
        sat.append(satir)
    o += tablo("Önerilen − referans, test F1 (parça / klip), dış tur başına", sat, ["Dış tur", "− (b)", "− (a)"])
    for ad in ("(b) sabit aday", "(a) bütçe farkındalıksız"):
        p, k = fark[(ad, "parca")], fark[(ad, "klip")]
        if p:
            o += [f"Eşlenik fark, önerilen − {ad} (dış turlar, n={len(p)}): parça {pm(p)}, klip {pm(k)}; "
                  f"önerilen üstün: parça {sum(x > 0 for x in p)}/{len(p)}, klip {sum(x > 0 for x in k)}/{len(k)}.", ""]
    return o


# ---------------------------------------------------------------- 7. tarif doğrulama

def bolum_dogrulama():
    o = h(7, "Tarif v2 doğrulama deneyi (yalnız iç doğrulama fold'u)")
    if not (DENEY / "tarif_dogrulama").exists():
        return o + ["(yok)", ""]
    import tarif_dogrulama as td
    import egitim_calistir as ec
    ayar = ayarlar.yukle()
    js = td.isler(ayar, argparse.Namespace(max_epoch=100, duman=False))
    depo = ec.Depo(DENEY / "tarif_dogrulama", "rapor")
    tampon = io.StringIO()
    with contextlib.redirect_stdout(tampon):
        td.rapor(depo, ayar, js)
    return o + ["```", tampon.getvalue().rstrip(), "```", ""]


# ---------------------------------------------------------------- ana

def master_bilgisi():
    """gorev.md'deki '**Master:** <MAKİNE>' satırı ve raporu üreten makine (CLAUDE.md kuralı)."""
    import platform
    import re
    yol = DENEY.parent / "gorev.md"
    m = re.search(r"^\*\*Master:\*\*\s*`?([A-Za-z0-9_-]+)", yol.read_text(encoding="utf-8"), re.M) if yol.exists() else None
    return f"Üreten makine: {platform.node()}; master: {m.group(1) if m else 'belirsiz (gorev.md yok)'}"


def uret(surumler):
    o = ["# Makale 1: sonuç raporu (otomatik üretildi, egitim/rapor.py)", "", master_bilgisi(), ""]
    kayitlar = {}
    for s in surumler:
        egd, ptqd, qatd = dizinler(s)
        kayitlar[s] = egitim_kayitlari(egd)
        o += [f"# Tarif {s}", ""]
        o += bolum_ana(s, kayitlar[s], egd) + bolum_k9(s, egd)
        b, oran = bolum_ptq(s, ptqd)
        o += b + bolum_qat(s, qatd, oran) + bolum_referans(s, kayitlar[s])
    if "v1" in kayitlar and "v2" in kayitlar:
        o += ["# Karşılaştırma ve doğrulama", ""] + bolum_karsilastirma(kayitlar["v1"], kayitlar["v2"])
    o += bolum_dogrulama()
    return "\n".join(o)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--surum", choices=["v1", "v2", "ikisi"], default="ikisi")
    ap.add_argument("--yaz", action="store_true", help="deney/rapor.md dosyasına da yaz")
    args = ap.parse_args()
    metin = uret(["v1", "v2"] if args.surum == "ikisi" else [args.surum])
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(metin)
    if args.yaz:
        (DENEY / "rapor.md").write_text(metin + "\n", encoding="utf-8")
        print(f"\n[yazıldı] {DENEY / 'rapor.md'}", file=sys.stderr)


if __name__ == "__main__":
    main()
