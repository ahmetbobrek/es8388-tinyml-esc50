"""Git referansı ile atomik iş talebi: iki makine aynı işi aynı anda alamaz.

Sorun: gorev_takip.Takip talebi önce yerel dosyaya yazar, diğer makineler bunu git eşitlemesinden
(dakikalar sonra) görür; bu pencerede iki makine aynı işi koşabilir.

Çözüm: her iş için uzakta (origin) bir referans oluşturulur:  refs/claims/<anahtar özeti>
  - Oluşturma, "referans yoksa" koşuluyla itilir (git push --force-with-lease=<ref>:). Aynı anda iki
    makine denerse sunucu yalnız birini kabul eder; kaybeden hemen başka iş seçer.
  - Nabız: sahibi referansı yeni bir commit'e taşır (kendi eski değerine karşı kilitle).
  - Bayat kilit: bir referansın değeri bayat_dk boyunca DEĞİŞMEDİĞİ, bu süre boyunca GÖZLEMLENDİĞİ
    zaman devralınır (eski değere karşı atomik). Saat farkına bağlı değildir.
  - Bitiş: refs/claims/<..> silinir, refs/claims-done/<..> oluşturulur (bitmiş iş yeniden alınamaz;
    sonuç dosyası git ile gecikmeli görünse bile).
Yeni altyapı gerekmez; mevcut depo ve kimlik bilgisi yeterlidir.
"""
import hashlib
import json
import subprocess
import time

BOS_AGAC = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"      # git'in boş ağaç nesnesi
AKTIF = "refs/claims/"
BITTI = "refs/claims-done/"
KIMLIK = ["-c", "user.name=claim", "-c", "user.email=claim@localhost"]


def ref_adi(anahtar, on_ek=None):
    return (on_ek or AKTIF) + hashlib.sha1(anahtar.encode("utf-8")).hexdigest()[:24]


class AtomikTalep:
    def __init__(self, kok, makine, kosu, uzak="origin", bayat_dk=15.0, zaman=time.time):
        self.kok, self.makine, self.kosu, self.uzak = str(kok), makine, kosu, uzak
        self.bayat = bayat_dk * 60
        self.zaman = zaman
        self.benim = {}         # anahtar -> son itilen commit (canlı taleplerim)
        self.gozlem = {}        # ref -> (sha, ilk görülme zamanı)
        self._git("hash-object", "-t", "tree", "-w", "--stdin", girdi="")    # boş ağaç nesnesi yerelde olsun

    # ---- git ----
    def _git(self, *arg, timeout=90, girdi=None):
        return subprocess.run(["git", *arg], cwd=self.kok, capture_output=True, text=True, timeout=timeout,
                              input=girdi)

    def _commit(self, anahtar):
        ileti = json.dumps({"anahtar": anahtar, "makine": self.makine, "kosu": self.kosu,
                            "t": round(self.zaman(), 3)}, ensure_ascii=False)
        r = self._git(*KIMLIK, "commit-tree", BOS_AGAC, "-m", ileti)
        if r.returncode:
            raise RuntimeError(f"commit-tree: {r.stderr.strip()}")
        return r.stdout.strip()

    def _it(self, sha, ref, beklenen):
        """beklenen: '' = referans yok olmalı; aksi halde uzaktaki mevcut değer bu olmalı. Atomik."""
        r = self._git("push", "-q", f"--force-with-lease={ref}:{beklenen}", self.uzak, f"{sha}:{ref}")
        return r.returncode == 0

    def _sil(self, ref, beklenen):
        r = self._git("push", "-q", f"--force-with-lease={ref}:{beklenen}", self.uzak, f":{ref}")
        return r.returncode == 0

    def liste(self):
        """Uzaktaki tüm talepler: (aktif, bitti) = ({ref: sha}, {ref: sha}). Ağ hatasında None."""
        r = self._git("ls-remote", self.uzak, AKTIF + "*", BITTI + "*")
        if r.returncode:
            return None
        aktif, bitti = {}, {}
        for s in r.stdout.splitlines():
            sha, ref = s.split()
            (bitti if ref.startswith(BITTI) else aktif)[ref] = sha
        return aktif, bitti

    def _sahibi(self, sha):
        """Commit iletisinden {makine, kosu}; yerelde yoksa çeker. Bulunamazsa {}."""
        r = self._git("log", "-1", "--format=%s", sha)
        if r.returncode:
            self._git("fetch", "-q", self.uzak, sha)
            r = self._git("log", "-1", "--format=%s", sha)
        try:
            return json.loads(r.stdout.strip())
        except ValueError:
            return {}

    # ---- talep ----
    def _gozle(self, aktif):
        simdi = self.zaman()
        for ref, sha in aktif.items():
            if ref not in self.gozlem or self.gozlem[ref][0] != sha:
                self.gozlem[ref] = (sha, simdi)

    def al(self, anahtar):
        """True: bu işi artık yalnız ben koşarım. False: başkasında (veya bitmiş).
        None: uzağa ulaşılamadı (ağ/git hatası); karar verilemedi, çağıran eski (jsonl) talebe düşer."""
        ref = ref_adi(anahtar)
        l = self.liste()
        if l is None:
            return None
        aktif, bitti = l
        self._gozle(aktif)
        if ref_adi(anahtar, BITTI) in bitti:
            return False
        sha = self._commit(anahtar)
        if ref not in aktif:
            ok = self._it(sha, ref, "")
        else:
            eski = aktif[ref]
            sahip = self._sahibi(eski)
            kendi_eski = sahip.get("makine") == self.makine and sahip.get("kosu") != self.kosu   # bu makinenin önceki koşusu
            bayat = self.zaman() - self.gozlem[ref][1] >= self.bayat
            if not (kendi_eski or bayat):
                return False
            ok = self._it(sha, ref, eski)
        if ok:
            self.benim[anahtar] = sha
            return True
        if self.liste() is None:        # itme reddi mi, ağ kopması mı? Ağ yoksa "başkasında" denemez
            return None
        return False

    def nabiz(self):
        """Canlı taleplerimin değerini yeniler; kaybettiklerimi döndürür (başkası devralmışsa)."""
        kayip = []
        for anahtar, eski in list(self.benim.items()):
            sha = self._commit(anahtar)
            if self._it(sha, ref_adi(anahtar), eski):
                self.benim[anahtar] = sha
            else:
                kayip.append(anahtar)
                del self.benim[anahtar]
        return kayip

    def bitti(self, anahtar):
        """İş bitti: bitti işareti önce konur, sonra aktif talep silinir (ara hâlde de iş alınamaz)."""
        eski = self.benim.pop(anahtar, None)
        self._it(self._commit(anahtar), ref_adi(anahtar, BITTI), "")
        if eski:
            self._sil(ref_adi(anahtar), eski)

    def birak(self, anahtar):
        """İş yarım bırakıldı: talep silinir, başkası alabilir."""
        eski = self.benim.pop(anahtar, None)
        if eski:
            self._sil(ref_adi(anahtar), eski)
