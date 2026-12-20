"""Aşama 7: eğitilmiş FP32 modelleri tam INT8'e çevirir (PTQ) ve FP32 ile eşleştirilmiş karşılaştırır.

Ne yapar (deney/egitim/modeller/ altındaki her dis{d}_{aday}_t{s}.keras için):
  1. Kalibrasyon verisi: YALNIZ o dış turun eğitim fold'larından, sessiz olmayan parçalardan
     sabit tohumla rastgele N parça (veri artırmasız, modelin kendi .norm.npz ölçeğiyle).
     Test fold'u kalibrasyona hiç girmez (rehber 10.3, makale 3.7).
  2. Tam INT8 dönüştürme: ağırlık, aktivasyon, giriş ve çıkış int8 (rastgele_model.py ile aynı
     dönüştürücü ayarları; tek fark temsilci verinin gerçek öznitelik olması).
  3. Aynı test parçalarında (dış turun test fold'u, eğitimdeki değerlendirmeyle birebir aynı
     küme) FP32 Keras ve INT8 TFLite yorumlayıcısı çalıştırılır; parça ve klip düzeyi
     Accuracy / Macro-F1, aradaki fark ve karar uyumu yazılır.
  4. Doğruluk kapısı: yeniden yüklenen FP32 modelin test F1'i, eğitim kaydındaki değerle
     aynı olmalı (fark > 1e-3 ise model/veri uyuşmazlığı vardır, iş durur).

Çıktılar:
  deney/ptq/<model>.int8.tflite     kart için INT8 model
  deney/ptq/ptq_sonuclar.jsonl      model başına bir satır
  deney/ptq/ptq_ozet.json           dış tur ve genel ortalama ± std

Kullanım:
  .venv\\Scripts\\python.exe egitim\\ptq.py                 # tüm modeller
  .venv\\Scripts\\python.exe egitim\\ptq.py --dis 1 --tohum 0  # tek model (deneme)
"""
import argparse
import json
import pathlib
import re
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ayarlar  # noqa: E402
import egitim_cekirdek as ec  # noqa: E402

KOK = pathlib.Path(__file__).resolve().parents[1]
# Dizinler tarif sürümüne göre (v1: deney/egitim, deney/ptq; v2: deney/egitim_v2, deney/ptq_v2)
_AYAR = ayarlar.yukle()
EGITIM_DIZIN = ayarlar.sonuc_dizini(_AYAR, "egitim")
MODEL_DIZIN = EGITIM_DIZIN / "modeller"
CIKTI = ayarlar.sonuc_dizini(_AYAR, "ptq")
DESEN = re.compile(r"dis(\d)_(.+)_t(\d)\.keras$")


def egitim_kayitlari():
    """Aşama 3 kayıtları: (dis_tur, aday, tohum) -> kayıt (hatasız, en erken)."""
    kayit = {}
    for yol in sorted(EGITIM_DIZIN.glob("sonuclar*.jsonl")):
        for satir in yol.read_text(encoding="utf-8").splitlines():
            if not satir.strip():
                continue
            r = json.loads(satir)
            if r.get("asama") != 3 or "hata" in r:
                continue
            k = (r["dis_tur"], r["aday"], r["tohum"])
            if k not in kayit or r["tarih"] < kayit[k]["tarih"]:
                kayit[k] = r
    return kayit


def veri_hazirla(aday, dis, ort, sap, n_kal, kal_tohum):
    """Kalibrasyon (eğitim fold'ları) ve test (dış tur fold'u) parçaları; normalizasyon modelinki."""
    ayar, idx, klip_fold, klip_hedef = ec._genel()
    tur, bant, hop_ms, _, _ = ec.aday_coz(aday)
    X = ec._oznitelik(f"{tur}_b{bant}_h{hop_ms}")
    foldlar = sorted(set(klip_fold.tolist()))
    egitim_foldlari = [f for f in foldlar if f != dis]

    # Kalibrasyon: eğitim fold'ları, sessiz olmayan parçalar, sabit tohum.
    e_mask = np.isin(klip_fold[idx["klip"]], egitim_foldlari) & ~idx["sessiz"]
    aday_sira = np.where(e_mask)[0]
    assert not np.isin(klip_fold[idx["klip"][aday_sira]], [dis]).any(), "test fold'u kalibrasyona karıştı"
    sec = np.sort(np.random.default_rng(kal_tohum).choice(aday_sira, size=n_kal, replace=False))
    kal = ((np.asarray(X[idx["klip"][sec], idx["parca"][sec]]) - ort) / sap)[..., None].astype(np.float32)

    # Test: egitim_cekirdek.kume() ile aynı küme (sessiz parçalar dahil).
    klipler = np.where(klip_fold == dis)[0]
    m = np.isin(idx["klip"], klipler)
    t_x = ((np.asarray(X[idx["klip"][m], idx["parca"][m]]) - ort) / sap)[..., None].astype(np.float32)
    return kal, t_x, klip_hedef[idx["klip"][m]], idx["klip"][m], ayar["veri"]["sinif_sayisi"], egitim_foldlari


def int8_donustur(model, kal):
    import tensorflow as tf

    def temsilci():
        for i in range(len(kal)):
            yield [kal[i:i + 1]]

    d = tf.lite.TFLiteConverter.from_keras_model(model)
    d.optimizations = [tf.lite.Optimize.DEFAULT]
    d.representative_dataset = temsilci
    d.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    d.inference_input_type = tf.int8
    d.inference_output_type = tf.int8
    return d.convert()


def int8_calistir(tflite, x):
    """INT8 yorumlayıcı; çıkış olasılıkları (dequantize) döner. Kartla aynı: parça parça."""
    import tensorflow as tf
    it = tf.lite.Interpreter(model_content=tflite, num_threads=1)
    it.allocate_tensors()
    gi, ci = it.get_input_details()[0], it.get_output_details()[0]
    g_olcek, g_sifir = gi["quantization"]
    c_olcek, c_sifir = ci["quantization"]
    q = np.clip(np.round(x / g_olcek) + g_sifir, -128, 127).astype(np.int8)
    out = np.empty((len(x), ci["shape"][-1]), np.float32)
    for i in range(len(x)):
        it.set_tensor(gi["index"], q[i:i + 1])
        it.invoke()
        out[i] = (it.get_tensor(ci["index"])[0].astype(np.float32) - c_sifir) * c_olcek
    bilgi = {"giris_olcek": float(g_olcek), "giris_sifir": int(g_sifir),
             "giris_kirpilan_oran": float(np.mean((np.round(x / g_olcek) + g_sifir < -128) |
                                                  (np.round(x / g_olcek) + g_sifir > 127)))}
    return out, bilgi


def olcutler(olas, y, klip, sinif):
    tahmin = np.argmax(olas, 1)
    kl = np.unique(klip)
    ort = np.stack([olas[klip == k].mean(0) for k in kl])
    ky = np.array([y[klip == k][0] for k in kl])
    kt = np.argmax(ort, 1)
    return ({"basari_parca": float(np.mean(tahmin == y)), "f1_parca": ec.macro_f1(y, tahmin, sinif),
             "basari_klip": float(np.mean(kt == ky)), "f1_klip": ec.macro_f1(ky, kt, sinif)}, tahmin, kt)


def tek_model(yol, kayitlar, args):
    import tensorflow as tf
    from rastgele_model import softmax_carpani

    dis, aday, tohum = int(DESEN.search(yol.name)[1]), DESEN.search(yol.name)[2], int(DESEN.search(yol.name)[3])
    t0 = time.time()
    norm = np.load(yol.with_suffix(".norm.npz"))
    kal, t_x, t_y, t_klip, sinif, egitim_foldlari = veri_hazirla(
        aday, dis, norm["ortalama"], norm["sapma"], args.kalibrasyon, args.kal_tohum)

    model = tf.keras.models.load_model(yol)
    fp32_olas = model.predict(t_x, batch_size=256, verbose=0)
    fp32, fp32_t, fp32_kt = olcutler(fp32_olas, t_y, t_klip, sinif)

    kayit = kayitlar.get((dis, aday, tohum))
    if kayit is None:
        sys.exit(f"{yol.name}: aşama 3 eğitim kaydı bulunamadı")
    fark_kayit = abs(fp32["f1_parca"] - kayit["test_f1_parca"])
    if fark_kayit > 1e-3:
        sys.exit(f"{yol.name}: yeniden yüklenen FP32 test F1 {fp32['f1_parca']:.4f}, kayıtta "
                 f"{kayit['test_f1_parca']:.4f}. Model ile veri uyuşmuyor, durduruldu.")

    tflite = int8_donustur(model, kal)
    sm = softmax_carpani(tflite)
    if sm <= 1.0:
        sys.exit(f"{yol.name}: Softmax çarpanı {sm:.3g} <= 1, kartta TFLM abort eder.")
    int8_olas, q_bilgi = int8_calistir(tflite, t_x)
    int8, int8_t, int8_kt = olcutler(int8_olas, t_y, t_klip, sinif)

    CIKTI.mkdir(parents=True, exist_ok=True)
    (CIKTI / yol.name.replace(".keras", ".int8.tflite")).write_bytes(tflite)

    r = {"model": yol.stem, "dis_tur": dis, "aday": aday, "tohum": tohum, "egitim_foldlari": egitim_foldlari,
         "test_fold": dis, "test_parca": int(len(t_y)), "test_klip": int(len(np.unique(t_klip))),
         "kalibrasyon_parca": args.kalibrasyon, "kalibrasyon_tohum": args.kal_tohum,
         "tflite_bayt": len(tflite), "softmax_carpani": round(sm, 3), **q_bilgi,
         **{f"fp32_{k}": round(v, 4) for k, v in fp32.items()},
         **{f"int8_{k}": round(v, 4) for k, v in int8.items()},
         **{f"fark_{k}": round(int8[k] - fp32[k], 4) for k in fp32},
         "karar_uyumu_parca": round(float(np.mean(fp32_t == int8_t)), 4),
         "karar_uyumu_klip": round(float(np.mean(fp32_kt == int8_kt)), 4),
         "olas_en_buyuk_fark": round(float(np.max(np.abs(fp32_olas - int8_olas))), 4),
         "kayit_fp32_f1_farki": round(fark_kayit, 6),
         "sure_s": round(time.time() - t0, 1), "tensorflow": tf.__version__,
         "tarih": time.strftime("%Y-%m-%dT%H:%M:%S")}
    print(f"{yol.stem}: F1 parça {fp32['f1_parca']:.4f} -> {int8['f1_parca']:.4f} "
          f"({r['fark_f1_parca']:+.4f}), klip {fp32['f1_klip']:.4f} -> {int8['f1_klip']:.4f} "
          f"({r['fark_f1_klip']:+.4f}), uyum {r['karar_uyumu_parca']:.3f}, {len(tflite)} B, {r['sure_s']} s",
          flush=True)
    return r


def ozet_yaz(satirlar):
    anahtarlar = ["fp32_f1_parca", "int8_f1_parca", "fark_f1_parca", "fp32_f1_klip", "int8_f1_klip",
                  "fark_f1_klip", "fp32_basari_klip", "int8_basari_klip", "karar_uyumu_parca", "karar_uyumu_klip"]
    turlar = {}
    for r in satirlar:
        turlar.setdefault(r["dis_tur"], []).append(r)
    tur_ort = {d: {k: float(np.mean([r[k] for r in rs])) for k in anahtarlar} | {"aday": rs[0]["aday"], "model": len(rs)}
               for d, rs in sorted(turlar.items())}
    # Raporlanan ± std: dış turlar arası (her tur önce tohumlar üzerinden ortalanır).
    genel = {k: {"ort": round(float(np.mean([t[k] for t in tur_ort.values()])), 4),
                 "std": round(float(np.std([t[k] for t in tur_ort.values()], ddof=1)), 4) if len(tur_ort) > 1 else None}
             for k in anahtarlar}
    genel["en_kotu_fark_f1_parca"] = round(min(r["fark_f1_parca"] for r in satirlar), 4)
    genel["en_kotu_fark_f1_klip"] = round(min(r["fark_f1_klip"] for r in satirlar), 4)
    oz = {"model_sayisi": len(satirlar), "dis_tur": {str(d): {k: (round(v, 4) if isinstance(v, float) else v)
                                                              for k, v in t.items()} for d, t in tur_ort.items()},
          "genel_dis_turlar_arasi": genel,
          "not": "std: dış turlar arası (ddof=1), her tur önce 3 tohumla ortalanır."}
    (CIKTI / "ptq_ozet.json").write_text(json.dumps(oz, indent=1, ensure_ascii=False), encoding="utf-8")
    return oz


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dis", type=int, help="yalnız bu dış tur")
    p.add_argument("--tohum", type=int, help="yalnız bu tohum")
    p.add_argument("--kalibrasyon", type=int, default=500, help="kalibrasyon parça sayısı (varsayılan 500)")
    p.add_argument("--kal-tohum", type=int, default=0, help="kalibrasyon seçiminin tohumu")
    args = p.parse_args()

    modeller = sorted(y for y in MODEL_DIZIN.glob("dis*_t*.keras")
                      if (args.dis is None or int(DESEN.search(y.name)[1]) == args.dis)
                      and (args.tohum is None or int(DESEN.search(y.name)[3]) == args.tohum))
    if not modeller:
        sys.exit("model bulunamadı")
    kayitlar = egitim_kayitlari()
    satirlar = [tek_model(y, kayitlar, args) for y in modeller]

    tam = args.dis is None and args.tohum is None
    ad = "ptq_sonuclar.jsonl" if tam else "ptq_deneme.jsonl"
    (CIKTI / ad).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in satirlar), encoding="utf-8")
    oz = ozet_yaz(satirlar) if tam else None
    if oz:
        g = oz["genel_dis_turlar_arasi"]
        print(f"\nGenel (dış turlar arası): F1 parça FP32 {g['fp32_f1_parca']['ort']:.4f} ± {g['fp32_f1_parca']['std']:.4f}"
              f" -> INT8 {g['int8_f1_parca']['ort']:.4f} ± {g['int8_f1_parca']['std']:.4f}"
              f" | F1 klip FP32 {g['fp32_f1_klip']['ort']:.4f} -> INT8 {g['int8_f1_klip']['ort']:.4f}"
              f" | en kötü fark parça {g['en_kotu_fark_f1_parca']:+.4f}, klip {g['en_kotu_fark_f1_klip']:+.4f}")
    print(f"Çıktı: {CIKTI / ad}")


if __name__ == "__main__":
    main()
