"""Çok makineli eğitim için iş talebi (kilit) kaydı, nabız ve git eşitleme.

Her makine yalnız kendi dosyalarına yazar, bu yüzden git'te birleştirme çakışması çıkmaz:
    deney/egitim/talepler_<makine>.jsonl   bu makinenin "aldım / bıraktım" olayları
    deney/egitim/sonuclar_<makine>.jsonl   bu makinenin biten işleri (egitim_calistir.Depo)
Okuyucu tüm makinelerin dosyalarını birleştirir.

Talep kuralı: bir iş, başka bir makinenin geçerliliği dolmamış "al" olayı varsa ve sonucu yoksa o
makinede sayılır. Çalışan makine, elindeki işlerin "al" olayını her eşitleme aralığında yeniler
(nabız) ve iter; her olay kendi geçerlilik süresini taşır (--oto-senkron ile 3 x aralık + 5 dk,
yoksa talep süresi). Makine ölürse (elektrik, donma, uyku) nabız kesilir, talep geçerliliğini
yitirir ve iş sahipsiz olur: başka makine kendi yeni işleri bitince onu baştan koşar.
Pencere kapatma / oturum kapatma / Windows kapanışı yakalanır ve talepler hemen bırakılır.
Git anlık değildir: iki makine aynı işi aynı anda koşabilir. Sonuç zararsız (iş iki kez koşar,
okuyucu en erken biteni kullanır), yalnız emek boşa gider.
"""
import contextlib
import datetime
import json
import os
import pathlib
import re
import socket
import subprocess
import sys
import threading
import time
import uuid

TALEP_SURE_DK = 120          # eşitleme yoksa: bir işin en uzun beklenen süresinin (~25 dk) epey üstü
KILIT = threading.RLock()    # dosya yazma/okuma ve git eşitlemesi tek seferde bir iş parçacığında
_son_senkron = [0.0]
_BOS = contextlib.nullcontext()


def makine_adi(ad=None):
    ad = ad or os.environ.get("EGITIM_MAKINE") or socket.gethostname()
    return re.sub(r"[^A-Za-z0-9_-]", "-", ad).strip("-") or "makine"


def gecerlilik_dk(oto_senkron_dk, talep_sure_dk=TALEP_SURE_DK):
    """Bir talep olayının geçerlilik süresi: nabız bunun içinde en az iki kez yenilenip itilmeli."""
    return max(15, 3 * oto_senkron_dk + 5) if oto_senkron_dk else talep_sure_dk


class Takip:
    def __init__(self, dizin, makine, sure_dk=TALEP_SURE_DK):
        self.dizin = pathlib.Path(dizin)
        self.makine = makine
        self.kosu = uuid.uuid4().hex[:8]
        self.sure = sure_dk * 60                # kendi olaylarımın geçerliliği; eski kayıtlarda varsayılan
        self.yol = self.dizin / f"talepler_{makine}.jsonl"
        self.son = {}
        self.aktif = set()                      # bu süreçte şu an koşan işler (nabız bunları yeniler)
        self.atomik = None                      # atomik_talep.AtomikTalep (atomik_ac ile açılır; yoksa yalnız jsonl)
        self.yenile()

    def yenile(self):
        son = {}
        with KILIT:
            for yol in sorted(self.dizin.glob("talepler_*.jsonl")):
                for s in yol.read_text(encoding="utf-8").splitlines():
                    try:
                        r = json.loads(s)
                    except ValueError:      # yarım yazılmış son satır
                        continue
                    son.setdefault(r["anahtar"], {})[r["makine"]] = r    # dosya sırası = zaman sırası
            self.son = son

    def _yaz(self, anahtarlar, olay, kilitle=True):
        t = round(time.time(), 1)
        zaman = datetime.datetime.now().isoformat(timespec="seconds")
        with (KILIT if kilitle else _BOS):
            self.dizin.mkdir(parents=True, exist_ok=True)
            with open(self.yol, "a", encoding="utf-8") as f:
                for a in anahtarlar:
                    r = {"anahtar": a, "makine": self.makine, "kosu": self.kosu, "olay": olay, "t": t,
                         "gecerlilik_s": self.sure, "zaman": zaman}
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    self.son.setdefault(a, {})[self.makine] = r
                f.flush()
                os.fsync(f.fileno())

    def atomik_ac(self, kok, bayat_dk=15.0):
        """Uzakta (origin) atomik talep: iki makine aynı işi aynı anda alamaz (bkz. atomik_talep.py).
        Yalnız eğitim koşusunda açılır; --durum / --rapor gibi okuma komutları ağa dokunmaz."""
        from atomik_talep import AtomikTalep
        self.atomik = AtomikTalep(kok, self.makine, self.kosu, bayat_dk=bayat_dk)

    def _atomik(self, ad, *arg):
        """Atomik talep işlemi; ağ/git hatası eğitimi asla düşürmez. Döner: sonuç ya da None."""
        if self.atomik is None:
            return None
        with KILIT:
            try:
                return getattr(self.atomik, ad)(*arg)
            except Exception as e:      # noqa: BLE001
                print(f"[atomik talep] {ad} hatası: {e}", flush=True)
                return None

    def al(self, anahtar):
        """True: iş benim. False: başka makine atomik olarak almış (ya da bitirmiş); işi alma.
        Atomik talep karar veremezse (ağ yok: None) eski jsonl talebiyle devam edilir; eğitim durmaz."""
        if self.atomik is not None and self._atomik("al", anahtar) is False:
            return False
        self.aktif.add(anahtar)
        self._yaz([anahtar], "al")
        return True

    def bitti(self, anahtar):
        """Sonucu kaydedildi; artık nabızla yenilenmez (sonucu olan işin talebine bakılmaz)."""
        self.aktif.discard(anahtar)
        self._atomik("bitti", anahtar)

    def birak(self, anahtar):
        self.aktif.discard(anahtar)
        self._yaz([anahtar], "birak")
        self._atomik("birak", anahtar)

    def acil_birak(self):
        """Kapanış işleyicisinden: kilit beklemeden (nabız git'teyse bile) koşan işleri bırak."""
        aktif = sorted(self.aktif)
        if aktif:
            self.aktif.clear()
            self._yaz(aktif, "birak", kilitle=False)

    def nabiz(self):
        """Koşan işlerimin taleplerini tazele. Döner: yenilenen iş sayısı."""
        aktif = sorted(self.aktif)
        if aktif:
            self._yaz(aktif, "al")
        if self.atomik is not None:
            kayip = self._atomik("nabiz") or []
            if kayip:
                print(f"[atomik talep] {len(kayip)} iş başka makineye devredildi (nabız gecikti): {kayip}", flush=True)
        return len(aktif)

    def _gecerli(self, r):
        return r["olay"] == "al" and time.time() - r["t"] < r.get("gecerlilik_s", self.sure)

    def _canli(self, r):
        if not self._gecerli(r):
            return False
        return r["makine"] != self.makine or r["kosu"] == self.kosu

    def baskasinda(self, anahtar):
        """Başka makinenin canlı talebi varsa makine adı, yoksa None."""
        for m, r in self.son.get(anahtar, {}).items():
            if m != self.makine and self._canli(r):
                return m
        return None

    def yarim_kalmis(self, anahtar):
        """Başka bir makine bu işi almış ama bitirmemiş mi (canlı değil)? Bu işler en sona bırakılır."""
        return any(m != self.makine for m in self.son.get(anahtar, {}))

    def durum(self, anahtar):
        """None (hiç talep yok) | ('canli', makine, dk) | ('sahipsiz', makine, dk, neden)."""
        gecmis = self.son.get(anahtar)
        if not gecmis:
            return None
        en_yeni = max(gecmis.values(), key=lambda r: r["t"])
        dk = max(0.0, (time.time() - en_yeni["t"]) / 60)
        for r in gecmis.values():
            # Gösterim için koşu kimliğine bakılmaz: --durum ayrı bir süreç olduğundan kendi koşu
            # kimliği vardır; eğitim süreci bu makinede çalışıyorsa talepleri yine "canlı" görünmeli.
            if self._gecerli(r):
                return ("canli", r["makine"], max(0.0, (time.time() - r["t"]) / 60))
        neden = "bırakıldı" if en_yeni["olay"] == "birak" else "nabız kesildi"
        return ("sahipsiz", en_yeni["makine"], dk, neden)

    def birak_hepsi(self, anahtarlar, her_kosu=False):
        """Bu makinenin (her_kosu: önceki koşular dahil) hâlâ açık talepleri bırakılır."""
        secilen = []
        for a in anahtarlar:
            r = self.son.get(a, {}).get(self.makine)
            if r and r["olay"] == "al" and (her_kosu or r["kosu"] == self.kosu):
                secilen.append(a)
        if secilen:
            self.aktif.difference_update(secilen)
            self._yaz(secilen, "birak")
        return len(secilen)

    def birak_acik(self, bitenler=()):
        """Bu makinenin (önceki koşular dahil) sonucu olmayan TÜM açık taleplerini bırakır. İş listesi
        kurmaz; ana koşu, referans (a)/(b) ve doğrulama işleri dahil kayıtlı her talep kapsanır.
        Atomik talep (uzak ref) burada açılmaz: bu makinenin eski koşusunun refleri bir sonraki
        alışta devralınır ya da bayatlar."""
        return self.birak_hepsi([a for a in self.son if a not in bitenler], her_kosu=True)


class Nabiz(threading.Thread):
    """Arka planda: her aralıkta koşan işlerin taleplerini yeniler ve git ile eşitler.
    Ana iş parçacığı TensorFlow eğitimi içinde beklerken de çalışır."""

    def __init__(self, takip, aralik_dk, senkron_fn):
        super().__init__(daemon=True, name="nabiz")
        self.takip, self.aralik, self.senkron_fn = takip, aralik_dk * 60, senkron_fn
        self.dur = threading.Event()

    def run(self):
        while not self.dur.wait(self.aralik):
            try:
                self.takip.nabiz()
                self.senkron_fn()
            except Exception as e:      # noqa: BLE001 - nabız eğitimi asla düşürmez
                print(f"[nabız] hata: {e}", flush=True)

    def durdur(self):
        self.dur.set()


_kapanis_ref = []


def kapanisi_yakala(fn):
    """Pencere kapatma, oturum kapatma, Windows kapanışı ve SIGTERM'de fn() çağrılır (talepleri
    bırakmak için; hızlı olmalı, git'e dokunmamalı). Windows'ta ayrıca eğitim sürerken
    bilgisayarın boşta uykuya geçmesi engellenir (kapak kapatma / elle uyku engellenmez)."""
    import signal

    def sigterm(_sig, _frm):
        fn()
        sys.exit(143)
    try:
        signal.signal(signal.SIGTERM, sigterm)
    except (ValueError, OSError):
        pass
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.windll.kernel32
    k32.SetThreadExecutionState(0x80000000 | 0x00000001)    # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    TIP = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)

    def isle(olay):
        if olay in (2, 5, 6):           # CTRL_CLOSE_EVENT, CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT
            try:
                fn()
            except Exception:           # noqa: BLE001
                pass
            return True                 # Windows süreci yine de sonlandırır; işimiz bitti
        return False                    # Ctrl+C / Ctrl+Break: Python'un kendi işleyicisi (finally çalışır)
    geri = TIP(isle)
    _kapanis_ref.append(geri)           # çöp toplayıcı silmesin
    k32.SetConsoleCtrlHandler(geri, True)


def _git(*arg, kok, timeout=180):
    return subprocess.run(["git", *arg], cwd=kok, capture_output=True, text=True, timeout=timeout)


def _bayat_kilidi_sil(kok, dk=10):
    """Yarıda öldürülmüş bir git komutundan kalan index.lock sonraki tüm eşitlemeleri bozar."""
    kilit = pathlib.Path(kok) / ".git" / "index.lock"
    try:
        if kilit.exists() and time.time() - kilit.stat().st_mtime > dk * 60:
            kilit.unlink()
    except OSError:
        pass


def git_senkron(dizin, makine, kok):
    """Kendi dosyalarını commit'ler, uzaktakini çeker (merge), iter. Eğitimi asla durdurmaz.
    Yalnız bu makinenin dosyaları + secim_dis*.json + modeller/ + modeller_referans/ + eski sonuclar.jsonl eklenir."""
    dizin = pathlib.Path(dizin)
    with KILIT:
        try:
            _bayat_kilidi_sil(kok)
            ad = [dizin / f"talepler_{makine}.jsonl", dizin / f"sonuclar_{makine}.jsonl", dizin / "sonuclar.jsonl",
                  dizin / "modeller", dizin / "modeller_referans", *dizin.glob("secim_dis*.json")]
            yollar = [str(p.relative_to(kok)) for p in ad if p.exists()]
            if yollar:
                _git("add", "--", *yollar, kok=kok)
                c = _git("commit", "-m", f"egitim: {makine} ilerleme", "--", *yollar, kok=kok)
                if c.returncode not in (0, 1):          # 1 = işlenecek değişiklik yok
                    return f"commit hatası: {c.stderr.strip()[:200]}"
            p = _git("pull", "--no-rebase", "--no-edit", "-q", kok=kok)
            if p.returncode:
                _git("merge", "--abort", kok=kok)
                return f"pull başarısız (elle birleştir): {(p.stderr or p.stdout).strip()[:300]}"
            s = _git("push", "-q", kok=kok)
            if s.returncode:
                return f"push başarısız: {s.stderr.strip()[:300]}"
            return "tamam"
        except Exception as e:      # ağ yok, git yok vb.
            return f"senkron atlandı: {e}"
        finally:
            _son_senkron[0] = time.time()


def senkron_zamani_mi(aralik_dk):
    return aralik_dk and time.time() - _son_senkron[0] >= aralik_dk * 60
