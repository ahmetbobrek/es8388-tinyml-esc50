"""Aşama 6 eğitim çekirdeği: TEK bir eğitim işini yapar (egitim_calistir.py çağırır).

Bir "iş" (sözlük) şu alanları taşır:
  aday            "logmel_b40_h20_d4_w64"
  dis_test        dış turun test fold'u (1-5). Eğitim ve doğrulamada ASLA kullanılmaz;
                  yalnız son aşamada (test_fold == dis_test) yüklenir.
  egitim_foldlari eğitim fold'ları (liste)
  val_fold        doğrulama fold'u (None: son eğitim, doğrulamasız)
  test_fold       None veya dis_test (yalnız son aşama)
  tohum, max_epoch, sabit_epoch (None: erken durdurma; sayı: o kadar epoch, doğrulamasız)
  Tarif v2 (ayarlar.toml [egitim_tarifi]): ev2_lr (Evre 2 hızı), ev2_sabir, ev2_max_epoch (doğrulamalı iş);
                  sabit_epoch2 = F (doğrulamasız iş: sabit_epoch E epoch 1e-3 + F epoch ev2_lr).
                  ev2_lr_listesi: yalnız tarif_dogrulama.py (her hızla Evre 2, v1 alanları değişmez).
  model_yolu      None veya .keras dosya yolu (son aşama kaydeder)

Ayarlar egitim_deneme.py ile aynıdır (Adam 1e-3, batch 64, erken durdurma sabır 10,
K-7 veri artırma, bant başına normalizasyon, sessiz parçalar eğitimden atılır). Zaman
kaydırma ve ses düzeyi artırmasının ayrıntısı egitim_deneme.py başlığındadır.
"""
import pathlib
import sys
import time

import numpy as np

KOK = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ayarlar  # noqa: E402

_ONBELLEK = {}


def aday_coz(kimlik):
    tur, b, h, d, w = kimlik.split("_")
    return tur, int(b[1:]), int(h[1:]), int(d[1:]), int(w[1:])


def _genel():
    if "genel" not in _ONBELLEK:
        ayar = ayarlar.yukle()
        idx = np.load(KOK / "data" / "oznitelik" / "parca_indeks.npz")
        klip_fold = np.zeros(2000, int)
        klip_fold[idx["klip"]] = idx["fold"]
        klip_hedef = np.zeros(2000, int)
        klip_hedef[idx["klip"]] = idx["hedef"]
        _ONBELLEK["genel"] = (ayar, {k: idx[k] for k in ("klip", "parca", "sessiz")}, klip_fold, klip_hedef)
    return _ONBELLEK["genel"]


def _oznitelik(oz_kimlik):
    if oz_kimlik not in _ONBELLEK:
        _ONBELLEK[oz_kimlik] = np.load(KOK / "data" / "oznitelik" / f"{oz_kimlik}.npy", mmap_mode="r")
    return _ONBELLEK[oz_kimlik]


def klip_kareleri(X, parca_basina_kare):
    """(klip, 9, kare, sütun) -> (klip, G, sütun); parçalar kare ızgarasına hizalı, çakışmalar tutarlı."""
    n, P, K, S = X.shape
    G = (P - 1) * parca_basina_kare + K
    out = np.full((n, G, S), np.nan, dtype=np.float32)
    for p in range(P):
        parca = X[:, p]
        bas = p * parca_basina_kare
        hedef = out[:, bas:bas + K]
        var = ~np.isnan(hedef)
        if var.any():
            assert np.max(np.abs(hedef[var] - parca[var])) < 1e-4, "çakışan kareler tutarsız"
        out[:, bas:bas + K] = parca
    assert not np.isnan(out).any()
    return out


def macro_f1(y, tahmin, sinif):
    f = []
    for c in range(sinif):
        tp = np.sum((y == c) & (tahmin == c))
        fp = np.sum((y != c) & (tahmin == c))
        fn = np.sum((y == c) & (tahmin != c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def _degerlendir(model, x, y, klip, sinif):
    """Parça düzeyi ve klip düzeyi (parça olasılıklarının ortalaması, K-2) başarı ölçütleri."""
    olas = model.predict(x, batch_size=256, verbose=0)
    tahmin = np.argmax(olas, axis=1)
    kl = np.unique(klip)
    ort = np.stack([olas[klip == k].mean(0) for k in kl])
    ky = np.array([y[klip == k][0] for k in kl])
    kt = np.argmax(ort, axis=1)
    return {"basari_parca": float(np.mean(tahmin == y)), "f1_parca": macro_f1(y, tahmin, sinif),
            "basari_klip": float(np.mean(kt == ky)), "f1_klip": macro_f1(ky, kt, sinif)}


def egit(is_, tf_is_parcacigi=None):
    """Tek eğitim; sonuç sözlüğü döndürür (hata olursa 'hata' alanı dolu)."""
    import tensorflow as tf
    sonuc = {"anahtar": is_["anahtar"], "aday": is_["aday"], "tohum": is_["tohum"]}
    t_basla = time.time()
    try:
        if tf_is_parcacigi and not _ONBELLEK.get("tf_ayarlandi"):
            tf.config.threading.set_intra_op_parallelism_threads(tf_is_parcacigi)
            tf.config.threading.set_inter_op_parallelism_threads(2)
            _ONBELLEK["tf_ayarlandi"] = True
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(is_["tohum"])
        import modeller

        ayar, idx, klip_fold, klip_hedef = _genel()
        tur, bant, hop_ms, derinlik, genislik = aday_coz(is_["aday"])
        oz_kimlik = f"{tur}_b{bant}_h{hop_ms}"
        sr = ayar["ses"]["ornekleme_hz"]
        hop = round(hop_ms * sr / 1000)
        kare_parca = 8000 // hop
        kayma_kare = round(ayar["veri_artirma"]["zaman_kaydirma_ms"] / hop_ms)
        db = ayar["veri_artirma"]["ses_duzeyi_db"]
        eps = ayar["oznitelik"]["log_epsilon"][f"b{bant}"]
        sinif = ayar["veri"]["sinif_sayisi"]

        dis_test = is_["dis_test"]
        egitim_foldlari = list(is_["egitim_foldlari"])
        val_fold = is_.get("val_fold")
        test_fold = is_.get("test_fold")
        # Sızıntı kapıları: dış turun test fold'u yalnız son aşamada ve yalnız test için yüklenir.
        assert dis_test not in egitim_foldlari, "test fold'u eğitime karıştı"
        assert val_fold != dis_test, "test fold'u doğrulamaya karıştı"
        assert test_fold in (None, dis_test), "yalnız dış turun test fold'u test edilebilir"
        assert val_fold is None or val_fold not in egitim_foldlari, "doğrulama eğitimle çakışıyor"

        X_tum = _oznitelik(oz_kimlik)
        egitim_klip = np.where(np.isin(klip_fold, egitim_foldlari))[0]
        Xe = klip_kareleri(np.asarray(X_tum[egitim_klip]), kare_parca)
        K, sutun = X_tum.shape[2], X_tum.shape[3]

        e_mask = np.isin(idx["klip"], egitim_klip)
        poz = {k: i for i, k in enumerate(egitim_klip)}
        e_klip = np.array([poz[k] for k in idx["klip"][e_mask]])
        e_parca = idx["parca"][e_mask]
        tut = ~idx["sessiz"][e_mask]
        e_klip, e_parca = e_klip[tut], e_parca[tut]
        e_y = klip_hedef[idx["klip"][e_mask]][tut]
        ar = np.arange(K)

        temel = Xe[e_klip[:, None], (e_parca * kare_parca)[:, None] + ar]
        ort = temel.reshape(-1, sutun).mean(0)
        sap = temel.reshape(-1, sutun).std(0) + 1e-8
        del temel

        def kume(fold):
            klipler = np.where(klip_fold == fold)[0]
            m = np.isin(idx["klip"], klipler)
            P = {k: i for i, k in enumerate(klipler)}
            Xf = np.asarray(X_tum[klipler])
            kl = np.array([P[k] for k in idx["klip"][m]])
            x = ((Xf[kl, idx["parca"][m]] - ort) / sap)[..., None].astype(np.float32)
            return x, klip_hedef[idx["klip"][m]], idx["klip"][m]

        v_x = v_y = v_klip = None
        if val_fold is not None:
            v_x, v_y, v_klip = kume(val_fold)

        G = Xe.shape[1]

        def artir(r):
            n = len(e_y)
            kayma = r.integers(-kayma_kare, kayma_kare + 1, n)
            bas = np.clip(e_parca * kare_parca + kayma, 0, G - K)
            x = Xe[e_klip[:, None], bas[:, None] + ar].copy()
            g2 = 10 ** (r.uniform(-db, db, n) / 10)
            if tur == "logmel":
                guc = np.maximum(np.exp(x.astype(np.float64)) - eps, 0)
                x = np.log(guc * g2[:, None, None] + eps).astype(np.float32)
            else:
                x[..., 0] += (np.sqrt(bant) * np.log(g2))[:, None].astype(np.float32)
            return ((x - ort) / sap)[..., None].astype(np.float32)

        model = modeller.ds_cnn((K, sutun), sinif, derinlik, genislik)
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
                      metrics=["accuracy"])

        class Dizi(tf.keras.utils.PyDataset):
            def __init__(self, tohum=is_["tohum"]):
                super().__init__()
                self.r = np.random.default_rng(tohum)
                self.on_epoch_end()

            def on_epoch_end(self):
                self.x = artir(self.r)
                self.perm = self.r.permutation(len(e_y))

            def __len__(self):
                return int(np.ceil(len(e_y) / 64))

            def __getitem__(self, i):
                s = self.perm[i * 64:(i + 1) * 64]
                return self.x[s], e_y[s]

        sabit = is_.get("sabit_epoch")
        ev2_hiz = is_.get("ev2_lr")             # tarif v2: Evre 2 öğrenme hızı (None: v1)
        t_egit = time.time()
        if sabit:
            gecmis = model.fit(Dizi(), epochs=int(sabit), verbose=0)
            en_iyi = int(sabit)
            val_kayip = None
            f_sabit = int(is_.get("sabit_epoch2") or 0)
            if ev2_hiz and f_sabit:             # v2 aşama 3 / son model: E epoch 1e-3 + F epoch ev2_lr, doğrulamasız
                model.compile(optimizer=tf.keras.optimizers.Adam(ev2_hiz), loss="sparse_categorical_crossentropy",
                              metrics=["accuracy"])
                gecmis2 = model.fit(Dizi(is_["tohum"] + 1000), epochs=f_sabit, verbose=0)
                gecmis.history["loss"] += gecmis2.history["loss"]
        else:
            erken = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
            gecmis = model.fit(Dizi(), validation_data=(v_x, v_y), epochs=int(is_["max_epoch"]),
                               callbacks=[erken], verbose=0)
            h = gecmis.history["val_loss"]
            en_iyi = int(np.argmin(h)) + 1
            val_kayip = float(h[en_iyi - 1])
        egit_sure = time.time() - t_egit
        epoch_sayisi = len(gecmis.history["loss"])

        sonuc.update({"epoch_sayisi": epoch_sayisi, "en_iyi_epoch": en_iyi, "egitim_sure_s": round(egit_sure, 1),
                      "parametre": int(model.count_params()), "egitim_parca": int(len(e_y)),
                      "egitim_kaybi_son": round(float(gecmis.history["loss"][-1]), 4)})
        if v_x is not None:
            d = _degerlendir(model, v_x, v_y, v_klip, sinif)
            sonuc.update({"val_kayip": round(val_kayip, 4), **{f"val_{k}": round(v, 4) for k, v in d.items()}})

        class Evre2Durdur(tf.keras.callbacks.Callback):
            """Doğrulama kaybıyla erken durdurma; başlangıç en iyi = Evre 1 sonu (iyileşme yoksa F=0)."""
            def __init__(self, en_iyi, sabir):
                super().__init__()
                self.en_iyi, self.sabir, self.bekle, self.f, self.agirlik = en_iyi, sabir, 0, 0, None

            def on_epoch_end(self, epoch, logs=None):
                if logs["val_loss"] < self.en_iyi:
                    self.en_iyi, self.f, self.bekle = logs["val_loss"], epoch + 1, 0
                    self.agirlik = self.model.get_weights()
                else:
                    self.bekle += 1
                    if self.bekle >= self.sabir:
                        self.model.stop_training = True

        def evre2(lr, w1, kayip1):
            """Evre 1'in geri yüklenmiş ağırlıklarından (w1) düşük hızla devam; doğrulama kaybıyla erken durdurma.
            Döner (durdurucu, değerlendirme); model sonunda en iyi Evre 2 ağırlıklarında (iyileşme yoksa w1)."""
            model.set_weights(w1)
            model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy",
                          metrics=["accuracy"])
            dur = Evre2Durdur(kayip1, int(is_["ev2_sabir"]))
            model.fit(Dizi(is_["tohum"] + 1000), validation_data=(v_x, v_y), epochs=int(is_["ev2_max_epoch"]),
                      callbacks=[dur], verbose=0)
            model.set_weights(dur.agirlik if dur.agirlik is not None else w1)
            return dur, _degerlendir(model, v_x, v_y, v_klip, sinif)

        # Tarif v2 doğrulama deneyi (ayarlar.toml [egitim_tarifi]): her aday hızla Evre 2, yalnız doğrulama fold'u.
        ev2_lr = is_.get("ev2_lr_listesi")
        if ev2_lr:
            assert test_fold is None and v_x is not None, "Evre 2 doğrulama deneyi test fold'una dokunmaz"
            w1 = model.get_weights()
            ev2 = {}
            for lr in ev2_lr:
                dur, d2 = evre2(lr, w1, val_kayip)
                ev2[f"{lr:g}"] = {"F": dur.f, "val_kayip": round(float(dur.en_iyi), 4),
                                  **{f"val_{k}": round(v, 4) for k, v in d2.items()}}
            sonuc["ev2"] = ev2
        # Tarif v2, aşama 1-2 (doğrulamalı): Evre 1 sonrası değerler ev1_* olarak saklanır; val_* artık Evre 2
        # SONRASI değerdir (aşama 1 eleme ve aşama 2 seçimi buna göre), en_iyi_epoch = E, ev2_F = F.
        elif ev2_hiz and not sabit:
            assert test_fold is None and v_x is not None, "doğrulamalı Evre 2 test fold'una dokunmaz"
            sonuc.update({k.replace("val_", "ev1_val_", 1): v for k, v in list(sonuc.items()) if k.startswith("val_")})
            dur, d2 = evre2(ev2_hiz, model.get_weights(), val_kayip)
            sonuc.update({"ev2_lr": ev2_hiz, "ev2_F": dur.f, "val_kayip": round(float(dur.en_iyi), 4),
                          **{f"val_{k}": round(v, 4) for k, v in d2.items()}})
        if ev2_hiz and sabit:
            sonuc.update({"ev2_lr": ev2_hiz, "ev2_F": int(is_.get("sabit_epoch2") or 0)})
        if test_fold is not None:
            t_x, t_y, t_klip = kume(test_fold)
            d = _degerlendir(model, t_x, t_y, t_klip, sinif)
            sonuc.update({f"test_{k}": round(v, 4) for k, v in d.items()})
        if is_.get("model_yolu"):
            yol = pathlib.Path(is_["model_yolu"])
            yol.parent.mkdir(parents=True, exist_ok=True)
            model.save(yol)
            np.savez(yol.with_suffix(".norm.npz"), ortalama=ort, sapma=sap)
    except Exception as e:  # noqa: BLE001 - iş hatası kaydedilir, yürütücü sürer
        sonuc["hata"] = f"{type(e).__name__}: {e}"[:300]
    sonuc["toplam_sure_s"] = round(time.time() - t_basla, 1)
    return sonuc
