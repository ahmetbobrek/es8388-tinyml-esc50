"""Şekil 2: Macro-F1 – gecikme ve Macro-F1 – arena ödünleşimi (bağımlılıksız SVG; PNG için Chrome/Edge).

Veri:
  y  = Aşama 1 doğrulama parça Macro-F1'i (tarif v2, iç tur 1, tek tohum); aday başına, o ana kadar
       Aşama 1'i biten dış turların ortalaması. Kaynak sınırları içindeki 84 aday: 5 dış tur. Gecikme sınırını aşan 12 aday:
       referans (a) koşuları ilerledikçe (şu an dış tur 1). Test verisi kullanılmaz.
  x  = ön eleme ölçümleri (rastgele ağırlıklı INT8 model, kartta): uçtan uca gecikme (Invoke ortancası +
       öznitelik süresi) ve tensör arenası (deney/onelme/sonuclar.csv, oznitelik_sure.csv).
Çıktı: sekiller/sekil2_odunlesim.svg (+ .png, Chrome/Edge bulunursa; 2x çözünürlük).

Kullanım: .venv\\Scripts\\python.exe egitim\\sekil_odunlesim.py
"""
import collections
import csv
import json
import math
import pathlib
import shutil
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ayarlar  # noqa: E402

KOK = pathlib.Path(__file__).resolve().parents[1]
ONELME = KOK / "deney" / "onelme"
CIKTI = KOK / "sekiller"

# Varsayılan doğrulanmış palet (dataviz references/palette.md), açık yüzey.
RENK = {"logmel": "#257de0", "mfcc": "#f47230"}
YUZEY, MUREKKEP, IKINCIL, IZGARA, EKSEN = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def veri():
    ayar = ayarlar.yukle()
    b = ayar["butce"]
    oz = {r["aday"]: float(r["ortanca_us"]) / 1000 for r in csv.DictReader(open(ONELME / "oznitelik_sure.csv", encoding="utf-8"))}
    olcum = {}
    for r in csv.DictReader(open(ONELME / "sonuclar.csv", encoding="utf-8")):
        if r["hata"] or not r["invoke_ortanca_ms"]:
            continue
        gecikme = float(r["invoke_ortanca_ms"]) + oz[f"{r['oznitelik']}_b{r['bant']}_h{r['kaydirma_ms']}"]
        arena = int(r["arena_bayt"])
        yer_ok = arena + 1024 <= b["arena_dahili_esik_bayt"] if r["kural_yeri"] == "dahili" else arena <= b["ram_max_bayt"]
        butcede = gecikme <= b["gecikme_max_ms"] and int(r["tflite_bayt"]) <= b["flash_max_model_bayt"] and yer_ok
        olcum[r["aday"]] = {"gecikme": gecikme, "arena": arena, "butcede": butcede, "tur": r["oznitelik"]}
    # Aşama 1 kayıtları: (dış tur, aday) başına en erken hatasız kayıt (yinelenen işler tek sayılır).
    ilk = {}
    dizin = ayarlar.sonuc_dizini(ayar, "egitim")
    for yol in sorted(dizin.glob("sonuclar*.jsonl")):
        for s in yol.read_text(encoding="utf-8").splitlines():
            if not s.strip():
                continue
            r = json.loads(s)
            if r.get("asama") != 1 or "hata" in r:
                continue
            k = (r["dis_tur"], r["aday"])
            if k not in ilk or r["tarih"] < ilk[k]["tarih"]:
                ilk[k] = r
    f1 = collections.defaultdict(list)
    for (_, aday), r in ilk.items():
        f1[aday].append(r["val_f1_parca"])
    noktalar = [{"aday": a, **o, "f1": sum(f1[a]) / len(f1[a]), "n": len(f1[a])} for a, o in olcum.items() if f1.get(a)]
    return noktalar, ayar


def svg(noktalar, ayar):
    son = ayar["secim"]["son_model_v2"]
    ref_b = ayar["secim"]["referans_b"]
    etiket = {son: "son yapılandırma", "logmel_b32_h20_d2_w128": "d2, w128 (dış 2, 3)", ref_b: "referans (b)"}
    gmax, esik = ayar["butce"]["gecikme_max_ms"], ayar["butce"]["arena_dahili_esik_bayt"] / 1000

    # Etiket yerleşimi (piksel ofseti, hizalama): (panel x, aday) -> (dx, dy, anchor); çizgiyle noktaya bağlanır.
    YERLESIM = {("gecikme", son): (0, -55, "middle"), ("gecikme", "d2"): (-50, -45, "end"),
                ("gecikme", ref_b): (40, 40, "start"),
                ("arena", son): (-60, -30, "end"), ("arena", "d2"): (-70, -55, "end"),
                ("arena", ref_b): (40, 40, "start")}
    G, Y = 1000, 490
    sol, ust, panel_g, panel_y, ara = 64, 92, 420, 320, 90
    ymin, ymax = 0.20, 0.60
    paneller = [
        {"baslik": "(a) Uçtan uca gecikme", "x": "gecikme", "olcek": 1, "xmin": 15, "xmax": 10000,
         "tik": [20, 50, 100, 200, 500, 1000, 2000, 5000], "cizgi": gmax, "cizgi_ad": f"{gmax} ms sınırı",
         "xbaslik": "uçtan uca gecikme, ms (log)"},
        {"baslik": "(b) Tensör arenası", "x": "arena", "olcek": 1e-3, "xmin": 10, "xmax": 400,
         "tik": [20, 50, 100, 200], "cizgi": esik, "cizgi_ad": f"dahili RAM eşiği ({esik:.0f} kB)",
         "xbaslik": "tensör arenası, kB (log)"},
    ]
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{G}" height="{Y}" viewBox="0 0 {G} {Y}" '
         f'font-family="Segoe UI, Helvetica, Arial, sans-serif" font-size="13">',
         f'<rect width="{G}" height="{Y}" fill="{YUZEY}"/>']
    # Gösterge (üstte, tek satır)
    lx = sol
    for ad, renk in (("log-Mel", RENK["logmel"]), ("MFCC", RENK["mfcc"])):
        o.append(f'<circle cx="{lx + 6}" cy="22" r="5" fill="{renk}"/>'
                 f'<text x="{lx + 16}" y="26" fill="{IKINCIL}">{ad}</text>')
        lx += 90
    o.append(f'<circle cx="{lx + 6}" cy="22" r="4.5" fill="{YUZEY}" stroke="{IKINCIL}" stroke-width="2"/>'
             f'<text x="{lx + 16}" y="26" fill="{IKINCIL}">gecikme sınırını aşan (ön elemede elenen)</text>')
    o.append(f'<text x="{sol}" y="50" fill="{IKINCIL}" font-size="12">y: Aşama 1 doğrulama parça Macro-F1 '
             f'(sınırlar içindeki adaylar: 5 dış tur ortalaması; sınırı aşanlar: biten dış turların ortalaması)</text>')

    for i, p in enumerate(paneller):
        x0 = sol + i * (panel_g + ara)
        lx0, lx1 = math.log10(p["xmin"]), math.log10(p["xmax"])

        def X(v, x0=x0, lx0=lx0, lx1=lx1):
            return x0 + (math.log10(v) - lx0) / (lx1 - lx0) * panel_g

        def Yp(v):
            return ust + (ymax - v) / (ymax - ymin) * panel_y

        o.append(f'<text x="{x0}" y="{ust - 8}" fill="{MUREKKEP}" font-weight="600">{p["baslik"]}</text>')
        for t in (0.2, 0.3, 0.4, 0.5, 0.6):
            o.append(f'<line x1="{x0}" x2="{x0 + panel_g}" y1="{Yp(t):.1f}" y2="{Yp(t):.1f}" stroke="{IZGARA}" stroke-width="1"/>'
                     f'<text x="{x0 - 8}" y="{Yp(t) + 4:.1f}" text-anchor="end" fill="{IKINCIL}">{t:.1f}</text>')
        o.append(f'<line x1="{x0}" x2="{x0 + panel_g}" y1="{ust + panel_y}" y2="{ust + panel_y}" stroke="{EKSEN}" stroke-width="1"/>')
        for t in p["tik"]:
            o.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{ust + panel_y}" y2="{ust + panel_y + 5}" stroke="{EKSEN}"/>'
                     f'<text x="{X(t):.1f}" y="{ust + panel_y + 20}" text-anchor="middle" fill="{IKINCIL}">{t:g}</text>')
        o.append(f'<text x="{x0 + panel_g / 2}" y="{ust + panel_y + 42}" text-anchor="middle" fill="{IKINCIL}">{p["xbaslik"]}</text>')
        if i == 0:
            o.append(f'<text transform="translate({x0 - 44},{ust + panel_y / 2}) rotate(-90)" text-anchor="middle" '
                     f'fill="{IKINCIL}">doğrulama Macro-F1 (parça)</text>')
        cx = X(p["cizgi"])
        o.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{ust}" y2="{ust + panel_y}" stroke="{MUREKKEP}" '
                 f'stroke-width="1.5" stroke-dasharray="5 4"/>'
                 f'<text x="{cx - 6:.1f}" y="{ust + panel_y - 8}" text-anchor="end" fill="{MUREKKEP}" font-size="12">{p["cizgi_ad"]}</text>')
        # Noktalar: önce sınırı aşanlar, sonra sınırlar içindekiler; vurgulananlar en üstte.
        sira = sorted(noktalar, key=lambda n: (n["aday"] in etiket, n["butcede"]))
        for n in sira:
            px, py = X(n[p["x"]] * p["olcek"]), Yp(n["f1"])
            renk = RENK[n["tur"]]
            if n["butcede"]:
                o.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5" fill="{renk}" stroke="{YUZEY}" stroke-width="2"/>')
            else:
                o.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{YUZEY}" stroke="{renk}" stroke-width="2"/>')
            if n["aday"] in etiket:
                o.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="8.5" fill="none" stroke="{MUREKKEP}" stroke-width="1.5"/>')
                lx_, ly_, ha = YERLESIM[(p["x"], n["aday"] if n["aday"] in (son, ref_b) else "d2")]
                tx, ty = px + lx_, py + ly_
                o.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{tx:.1f}" y2="{ty + (5 if ha == 'middle' else -4):.1f}" stroke="{IKINCIL}" stroke-width="1"/>'
                         f'<text x="{tx + {"start": 4, "end": -4}.get(ha, 0):.1f}" y="{ty:.1f}" text-anchor="{ha}" fill="{MUREKKEP}" '
                         f'font-size="12">{etiket[n["aday"]]}</text>')
    o.append("</svg>")
    return "\n".join(o), G, Y


def png(svg_yol, png_yol, g, y):
    tarayici = next((p for p in (shutil.which("chrome"), r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                                 r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
                     if p and pathlib.Path(p).exists()), None)
    if not tarayici:
        print("Chrome/Edge yok: PNG üretilmedi (SVG hazır).")
        return
    html = svg_yol.with_suffix(".html")
    html.write_text(f'<html><body style="margin:0"><img src="{svg_yol.name}" width="{g}" height="{y}"></body></html>', encoding="utf-8")
    subprocess.run([tarayici, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                    f"--window-size={g},{y}", f"--screenshot={png_yol}", html.as_uri()], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
    html.unlink()


def main():
    noktalar, ayar = veri()
    metin, g, y = svg(noktalar, ayar)
    CIKTI.mkdir(exist_ok=True)
    s = CIKTI / "sekil2_odunlesim.svg"
    s.write_text(metin, encoding="utf-8")
    png(s, s.with_suffix(".png"), g, y)
    ic = [n for n in noktalar if n["butcede"]]
    dis = [n for n in noktalar if not n["butcede"]]
    print(f"sınırlar içinde {len(ic)} aday (dış tur sayısı {sorted({n['n'] for n in ic})}), gecikme sınırını aşan {len(dis)} aday "
          f"(dış tur sayısı {sorted({n['n'] for n in dis})}); y aralığı {min(n['f1'] for n in noktalar):.3f}–"
          f"{max(n['f1'] for n in noktalar):.3f}")
    print(f"Çıktı: {s}")


if __name__ == "__main__":
    main()
