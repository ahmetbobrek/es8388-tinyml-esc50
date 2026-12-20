"""Son model (K-9, ayarlar.toml [secim] son_model_v2) için tam INT8 dönüşümü (PTQ).

Son modeller 5 fold'un tamamıyla eğitildiğinden ayrılmış test verisi YOKTUR; başarım iç içe
çapraz doğrulamadan raporlanır (deney/ptq_v2/ptq_ozet.json). Bu betik yalnız dönüşümü yapar ve
dönüşümün doğruluğunu denetler:
  1. Kalibrasyon: ptq.py ile aynı kural (500 sessiz olmayan parça, tohum 0), burada 5 fold'un tamamından.
  2. Tam INT8 (ptq.int8_donustur, aynı dönüştürücü ayarları); Softmax çarpanı > 1 kapısı.
  3. FP32 ve INT8 tüm 18 000 parçada çalıştırılır; karar uyumu ve olasılık farkı yazılır.
     Bu değerler EĞİTİM verisindedir: başarım değil, yalnız dönüşüm eşdeğerliği göstergesidir.
Karta giden model: tohum 0 (önceden belirlenmiş, başarıma bakılmadan; 2026-12-16).

Çıktılar (deney/ptq_v2/son/):
  son_<aday>_t<s>.int8.tflite    INT8 modeller
  son_<aday>_t0_model_data.cc    karta gidecek modelin C dizisi (firmware'e elle kopyalanır)
  ptq_son.json                   model başına denetim kaydı

Kullanım: .venv\\Scripts\\python.exe egitim\\ptq_son.py
"""
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ayarlar  # noqa: E402
import egitim_cekirdek as ec  # noqa: E402
import ptq  # noqa: E402

KARTA_GIDEN_TOHUM = 0
N_KAL, KAL_TOHUM = 500, 0


def veri(aday, ort, sap):
    _, idx, klip_fold, klip_hedef = ec._genel()
    tur, bant, hop_ms, _, _ = ec.aday_coz(aday)
    X = ec._oznitelik(f"{tur}_b{bant}_h{hop_ms}")
    aday_sira = np.where(~idx["sessiz"])[0]
    sec = np.sort(np.random.default_rng(KAL_TOHUM).choice(aday_sira, size=N_KAL, replace=False))
    kal = ((np.asarray(X[idx["klip"][sec], idx["parca"][sec]]) - ort) / sap)[..., None].astype(np.float32)
    tum = ((np.asarray(X[idx["klip"], idx["parca"]]) - ort) / sap)[..., None].astype(np.float32)
    return kal, tum, klip_hedef[idx["klip"]], idx["klip"]


def main():
    import tensorflow as tf
    from rastgele_model import c_dizisi, softmax_carpani

    ayar = ayarlar.yukle()
    aday = ayar["secim"]["son_model_v2"]
    giris = ayarlar.sonuc_dizini(ayar, "egitim") / "modeller_son"
    cikti = ayarlar.sonuc_dizini(ayar, "ptq") / "son"
    cikti.mkdir(parents=True, exist_ok=True)
    sinif = ayar["veri"]["sinif_sayisi"]
    satirlar = []
    for yol in sorted(giris.glob(f"son_{aday}_t*.keras")):
        t0 = time.time()
        tohum = int(yol.stem.rsplit("_t", 1)[1])
        norm = np.load(yol.with_suffix(".norm.npz"))
        kal, tum, y, klip = veri(aday, norm["ortalama"], norm["sapma"])
        model = tf.keras.models.load_model(yol)
        fp32_olas = model.predict(tum, batch_size=256, verbose=0)
        tflite = ptq.int8_donustur(model, kal)
        sm = softmax_carpani(tflite)
        if sm <= 1.0:
            sys.exit(f"{yol.name}: Softmax çarpanı {sm:.3g} <= 1, kartta TFLM abort eder.")
        int8_olas, q = ptq.int8_calistir(tflite, tum)
        fp32, fp32_t, fp32_kt = ptq.olcutler(fp32_olas, y, klip, sinif)
        int8, int8_t, int8_kt = ptq.olcutler(int8_olas, y, klip, sinif)
        (cikti / f"{yol.stem}.int8.tflite").write_bytes(tflite)
        if tohum == KARTA_GIDEN_TOHUM:
            (cikti / f"{yol.stem}_model_data.cc").write_text(c_dizisi(tflite, f"{yol.stem}.int8"), encoding="utf-8")
        r = {"model": yol.stem, "aday": aday, "tohum": tohum, "karta_giden": tohum == KARTA_GIDEN_TOHUM,
             "kalibrasyon_parca": N_KAL, "kalibrasyon_tohum": KAL_TOHUM, "kalibrasyon_foldlari": [1, 2, 3, 4, 5],
             "tflite_bayt": len(tflite), "softmax_carpani": round(sm, 3), **q,
             "denetim_parca": int(len(y)),
             "karar_uyumu_parca": round(float(np.mean(fp32_t == int8_t)), 4),
             "karar_uyumu_klip": round(float(np.mean(fp32_kt == int8_kt)), 4),
             "olas_en_buyuk_fark": round(float(np.max(np.abs(fp32_olas - int8_olas))), 4),
             "olas_ort_fark": round(float(np.mean(np.abs(fp32_olas - int8_olas))), 5),
             "egitim_verisi_fp32_f1_parca": round(fp32["f1_parca"], 4),
             "egitim_verisi_int8_f1_parca": round(int8["f1_parca"], 4),
             "not": "Denetim parçaları eğitim verisidir; F1 değerleri başarım değil, dönüşüm denetimidir.",
             "sure_s": round(time.time() - t0, 1), "tensorflow": tf.__version__,
             "tarih": time.strftime("%Y-%m-%dT%H:%M:%S")}
        satirlar.append(r)
        print(f"{yol.stem}: {len(tflite)} B, softmax x{sm:.2f}, karar uyumu parça {r['karar_uyumu_parca']:.4f} "
              f"klip {r['karar_uyumu_klip']:.4f}, olas. en büyük fark {r['olas_en_buyuk_fark']}, {r['sure_s']} s", flush=True)
    if not satirlar:
        sys.exit(f"{giris} içinde son_{aday}_t*.keras yok")
    (cikti / "ptq_son.json").write_text(json.dumps(satirlar, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Çıktı: {cikti}")


if __name__ == "__main__":
    main()
