"""Eğitilmiş INT8 model, aynı mimarinin rastgele ağırlıklı (ön eleme) INT8 modelinden neden 4–7 KB büyük?

Aynı adayı iki yoldan INT8 TFLite'a çevirir ve flatbuffer düzeyinde karşılaştırır:
  rastgele : modeller.ds_cnn + rastgele_model.sinyal_koruyan_agirliklar + rastgele_model.int8_tflite
             (ön elemede karta giden modelle aynı yol, tohum 0)
  eğitilmiş: deney/ptq_v2/son/son_<aday>_t0.int8.tflite (ptq_son.py çıktısı)
Karşılaştırılan: dosya boyutu, op listesi, tensör sayısı, tensör başına tip/şekil/nicemleme/tampon boyutu,
                 meta veri tamponları. Fark dökümü ekrana ve deney/kart_v2/int8_boyut_farki.json'a yazılır.

Kullanım: .venv\\Scripts\\python.exe egitim\\int8_boyut_farki.py [--aday logmel_b32_h20_d4_w128]
"""
import argparse
import json
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
KOK = pathlib.Path(__file__).resolve().parents[1]
CIKTI = KOK / "deney" / "kart_v2" / "int8_boyut_farki.json"


def tensor_dokumu(tflite):
    """Flatbuffer şemasından tensör ve tampon dökümü (boyutlar bayt)."""
    from tensorflow.lite.python import schema_py_generated as fb
    m = fb.Model.GetRootAsModel(tflite, 0)
    tamponlar = [m.Buffers(i).DataLength() for i in range(m.BuffersLength())]
    sg = m.Subgraphs(0)
    tensorler = []
    for i in range(sg.TensorsLength()):
        t = sg.Tensors(i)
        q = t.Quantization()
        n_olcek = q.ScaleLength() if q is not None else 0
        n_sifir = q.ZeroPointLength() if q is not None else 0
        n_minmax = (q.MinLength() + q.MaxLength()) if q is not None else 0
        tensorler.append({
            "ad": t.Name().decode(), "tip": int(t.Type()), "sekil": [int(t.Shape(k)) for k in range(t.ShapeLength())],
            "tampon": int(t.Buffer()), "tampon_bayt": tamponlar[t.Buffer()],
            "olcek_sayisi": n_olcek, "sifir_sayisi": n_sifir, "minmax_sayisi": n_minmax,
            "sekil_imzasi": int(t.ShapeSignatureLength()),
            "nicemleme_bayt": n_olcek * 4 + n_sifir * 8 + n_minmax * 4,
        })
    oplar = []
    for i in range(sg.OperatorsLength()):
        o = sg.Operators(i)
        kod = m.OperatorCodes(o.OpcodeIndex())
        oplar.append(int(kod.BuiltinCode() if kod.BuiltinCode() else kod.DeprecatedBuiltinCode()))
    meta = []
    for i in range(m.MetadataLength()):
        md = m.Metadata(i)
        meta.append({"ad": md.Name().decode(), "bayt": tamponlar[md.Buffer()]})
    imza = m.SignatureDefsLength()
    return {"bayt": len(tflite), "tensor_sayisi": len(tensorler), "tensorler": tensorler, "oplar": oplar,
            "tampon_toplam": sum(tamponlar), "tampon_sayisi": len(tamponlar), "meta": meta, "imza_sayisi": imza}


def ozet(d):
    agirlik = sum(t["tampon_bayt"] for t in d["tensorler"])
    nicem = sum(t["nicemleme_bayt"] for t in d["tensorler"])
    meta = sum(x["bayt"] for x in d["meta"])
    ad = sum(len(t["ad"].encode()) for t in d["tensorler"])
    minmax = sum(t["minmax_sayisi"] for t in d["tensorler"])
    imza_v = sum(t["sekil_imzasi"] for t in d["tensorler"])
    return {"dosya": d["bayt"], "tensor": d["tensor_sayisi"], "op": len(d["oplar"]), "agirlik_tampon": agirlik,
            "tampon_toplam": d["tampon_toplam"], "tampon_sayisi": d["tampon_sayisi"],
            "nicemleme_param": nicem, "minmax_sayisi": minmax, "sekil_imzasi_eleman": imza_v, "tensor_adi": ad,
            "meta": meta, "meta_adlari": [x["ad"] for x in d["meta"]],
            "imza": d["imza_sayisi"], "diger": d["bayt"] - d["tampon_toplam"] - nicem - ad}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--aday", default="logmel_b32_h20_d4_w128")
    args = ap.parse_args()
    import tensorflow as tf
    import modeller
    import rastgele_model

    egitilmis_yol = KOK / "deney" / "ptq_v2" / "son" / f"son_{args.aday}_t0.int8.tflite"
    if not egitilmis_yol.exists():                       # son model değilse dış tur modellerinden ilki
        egitilmis_yol = sorted((KOK / "deney" / "ptq_v2").glob(f"dis*_{args.aday}_t0.int8.tflite"))[0]
    egitilmis = egitilmis_yol.read_bytes()
    it = tf.lite.Interpreter(model_content=egitilmis)
    giris = it.get_input_details()[0]["shape"]            # (1, çerçeve, bant, 1)
    giris_sekli = (int(giris[1]), int(giris[2]))
    m = re.match(r"(logmel|mfcc)_b(\d+)_h(\d+)_d(\d+)_w(\d+)$", args.aday)
    derinlik, genislik = int(m.group(4)), int(m.group(5))

    model = modeller.ds_cnn(giris_sekli, 50, derinlik, genislik)
    rastgele_model.sinyal_koruyan_agirliklar(model, giris_sekli, 0)
    rastgele = rastgele_model.int8_tflite(model, giris_sekli, 0)

    dr, de = tensor_dokumu(rastgele), tensor_dokumu(egitilmis)
    oz = {"rastgele": ozet(dr), "egitilmis": ozet(de)}
    print(f"aday {args.aday}, giriş {giris_sekli}, eğitilmiş dosya {egitilmis_yol.name}")
    for k in ("dosya", "tensor", "op", "agirlik_tampon", "tampon_toplam", "tampon_sayisi", "nicemleme_param",
              "minmax_sayisi", "sekil_imzasi_eleman", "tensor_adi", "meta", "imza", "diger"):
        print(f"  {k:16s} rastgele {oz['rastgele'][k]:>8}  eğitilmiş {oz['egitilmis'][k]:>8}  fark {oz['egitilmis'][k] - oz['rastgele'][k]:>+7}")
    print("  meta (rastgele):", oz["rastgele"]["meta_adlari"], " meta (eğitilmiş):", oz["egitilmis"]["meta_adlari"])
    print("  op dizisi aynı mı:", dr["oplar"] == de["oplar"])

    # Tensörleri sıra/şekil üzerinden eşle: şekil+tip çoklu kümesi farkı ve tampon boyutu farkları
    def anahtar(t):
        return (tuple(t["sekil"]), t["tip"])
    from collections import Counter
    cr, ce = Counter(anahtar(t) for t in dr["tensorler"]), Counter(anahtar(t) for t in de["tensorler"])
    print("  yalnız eğitilmişte olan tensör (şekil, tip):", list((ce - cr).elements()))
    print("  yalnız rastgelede olan tensör (şekil, tip):", list((cr - ce).elements()))
    # Aynı (şekil,tip) için tampon/nicemleme boyutu farkı
    farklar = []
    for k in set(cr) | set(ce):
        br = sorted(t["tampon_bayt"] + t["nicemleme_bayt"] for t in dr["tensorler"] if anahtar(t) == k)
        be = sorted(t["tampon_bayt"] + t["nicemleme_bayt"] for t in de["tensorler"] if anahtar(t) == k)
        if br != be:
            farklar.append({"sekil_tip": [list(k[0]), k[1]], "rastgele": br, "egitilmis": be})
    print("  aynı şekil/tipte boyutu farklı tensörler:", json.dumps(farklar)[:1500])
    # Eğitilmişte adı farklı olan tensörler (ör. ek op)
    adr = {t["ad"] for t in dr["tensorler"]}
    ade = {t["ad"] for t in de["tensorler"]}
    print("  yalnız eğitilmişte olan adlar:", sorted(ade - adr)[:20])
    print("  yalnız rastgelede olan adlar:", sorted(adr - ade)[:20])

    CIKTI.parent.mkdir(parents=True, exist_ok=True)
    onceki = json.loads(CIKTI.read_text(encoding="utf-8")) if CIKTI.exists() else {}
    if "aday" in onceki:                                  # eski tek kayıtlı biçim
        onceki = {onceki["aday"]: onceki}
    onceki[args.aday] = {"aday": args.aday, "giris_sekli": giris_sekli, "ozet": oz,
                                 "op_dizisi_ayni": dr["oplar"] == de["oplar"],
                                 "yalniz_egitilmis_tensor": [list(x) for x in (ce - cr).elements()],
                                 "yalniz_rastgele_tensor": [list(x) for x in (cr - ce).elements()],
                                 "boyutu_farkli": farklar,
                                 "yalniz_egitilmis_ad": sorted(ade - adr), "yalniz_rastgele_ad": sorted(adr - ade),
                                 "egitilmis_dosya": str(egitilmis_yol.relative_to(KOK))}
    CIKTI.write_text(json.dumps(onceki, ensure_ascii=False, indent=1), encoding="utf-8")
    print("yazıldı:", CIKTI.relative_to(KOK))


if __name__ == "__main__":
    main()
