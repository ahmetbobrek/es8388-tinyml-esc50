"""Referans (a) makale özeti: seçimler, bütçe, sıralama, ek iş sayısı ve süre.
Salt okunur; deney/egitim_v2 ve deney/onelme okur, ekrana yazar."""
import csv, glob, json, collections, statistics as st

D = "deney/egitim_v2/"
kayit = {}
for y in sorted(glob.glob(D + "sonuclar*.jsonl")):
    for l in open(y, encoding="utf-8"):
        r = json.loads(l)
        if r.get("hata"):
            continue
        a = r["anahtar"]
        if a not in kayit or (r.get("tarih", ""), r.get("makine", "")) < (kayit[a].get("tarih", ""), kayit[a].get("makine", "")):
            kayit[a] = r
onl = {r["aday"]: r for r in csv.DictReader(open("deney/onelme/sonuclar.csv", encoding="utf-8"))}
butce_disi = {a for a, r in onl.items() if r["kural_yeri"] == "psram" or float(r["invoke_ortanca_ms"] or 0) > 500}
print("bütçe dışı aday:", len(butce_disi))

def sec(k, ek=""):
    return json.load(open(f"{D}secim_dis{k}{ek}.json", encoding="utf-8"))

sec_set = {}
tum = collections.defaultdict(lambda: [0, 0.0])
for k in range(1, 6):
    ana, ra = sec(k), sec(k, "_refa")
    sa = ra["secilen"]; sp = ana["secilen"]
    sira = [x["aday"] for x in ra["adaylar"]]
    ort_ra = {x["aday"]: x["ort_val_f1"] for x in ra["adaylar"]}
    t = lambda tag, a: [r for r in kayit.values() if r["anahtar"].startswith(f"{tag}|{k}|") and r["aday"] == a]
    def f1(rs, m):
        per = collections.defaultdict(list)
        for r in rs: per[r["tohum"]].append(r[m])
        return statistics_mean([x for v in per.values() for x in v])
    def statistics_mean(x): return sum(x)/len(x)
    ta = t("Ra", sa); tp = [r for r in kayit.values() if r["asama"] == 3 and r["dis_tur"] == k and r["aday"] == sp]
    o = onl[sa]
    print(f"dış {k}: (a)={sa} bütçe_dışı={sa in butce_disi} gecikme={float(o['invoke_ortanca_ms']):.0f} ms arena={o['arena_bayt']} B | "
          f"önerilen={sp} sıra(a-A2)={sira.index(sp)+1 if sp in sira else 'yok'}/{len(sira)} | "
          f"(a) test parça={f1(ta,'test_f1_parca'):.3f} klip={f1(ta,'test_f1_klip'):.3f} n={len(ta)} | "
          f"A2'deki bütçe dışı aday sayısı={sum(a in butce_disi for a in sira)}")
    sec_set[k] = (set(sira), set(x["aday"] for x in ana["adaylar"]))

# Ek iş: (a)'nın gerek duyduğu − önerilen yöntemin gerek duyduğu işler
top = {k: (set(x["aday"] for x in sec(k, "_refa")["adaylar"]), set(x["aday"] for x in sec(k)["adaylar"])) for k in range(1, 6)}
ek = collections.defaultdict(list); ana_rs = []; diger = []
for a, r in kayit.items():
    if a.startswith("Rb|"):
        continue
    if a.startswith("Ra|"):
        ek["aşama3 (Ra)"].append(r); continue
    if r["asama"] == 3:
        ana_rs.append(r)
    elif r["asama"] == 1:
        (ek["aşama1 bütçe dışı"] if r["aday"] in butce_disi else ana_rs).append(r)
    elif r["asama"] == 2:
        ra_, an_ = top[r["dis_tur"]]
        if r["aday"] in an_:
            ana_rs.append(r)
        elif r["aday"] in ra_:
            ek["aşama2 bütçe dışı" if r["aday"] in butce_disi else "aşama2 bütçe içi (yalnız a'nın ilk 10'unda)"].append(r)
        else:
            # İki ilk 10'da da olmayan aday: referans (b)'nin epoch bulma iç turları gibi; (a)'nın ek işi değildir.
            diger.append(r)
print(f"ek işe sayılmayan aşama 2 işleri (iki ilk 10'da da yok, ör. referans b): {len(diger)} iş, "
      f"{sum(r.get('toplam_sure_s', 0) for r in diger)/3600:.1f} saat, adaylar={sorted({r['aday'] for r in diger})}")
def sure(rs): return sum(r.get("toplam_sure_s", 0) for r in rs) / 3600
for ad, rs in ek.items():
    print(f"{ad}: {len(rs)} iş, {sure(rs):.1f} saat, ort {60*sure(rs)/len(rs):.1f} dk")
ek_say = sum(len(v) for v in ek.values()); ek_sa = sum(sure(v) for v in ek.values())
print(f"ek toplam: {ek_say} iş, {ek_sa:.1f} saat")
print(f"önerilen aşama 1–3: {len(ana_rs)} iş, {sure(ana_rs):.1f} saat")
for s_ in (1, 2, 3):
    rs = [r for r in ana_rs if r["asama"] == s_]; print(f"  aşama {s_}: {len(rs)} iş, {sure(rs):.1f} saat")
print(f"oran: ek/önerilen = %{100*ek_sa/sure(ana_rs):.0f}; toplam kat = {(ek_sa+sure(ana_rs))/sure(ana_rs):.2f}")
bi = [r["toplam_sure_s"] for a, r in kayit.items() if a.startswith("1|") and r["aday"] not in butce_disi]
bd = [r["toplam_sure_s"] for a, r in kayit.items() if a.startswith("1|") and r["aday"] in butce_disi]
print(f"aşama 1 ort süre: bütçe içi {st.mean(bi)/60:.1f} dk (n={len(bi)}), dışı {st.mean(bd)/60:.1f} dk (n={len(bd)}), oran {st.mean(bd)/st.mean(bi):.1f}")
