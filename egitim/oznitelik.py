"""Reference log-Mel / MFCC feature code for Makale 1.

Purpose: the single definition of the features. Training, the quiet-room
analysis and the C implementation on the board must all match this file.
Every parameter comes from deney/ayarlar.toml:
  - input: int16-scale samples divided by [ses] olcek_boleni (-> -1..+1)
  - frames: [oznitelik] cerceve_ornek samples, hop from the candidate, no
    padding (center=False): count = (N - frame) // hop + 1
  - window: periodic Hann of length cerceve_ornek, zero-padded to fft_boyutu
  - power spectrum: |rfft|^2 (no scaling), fft_boyutu // 2 + 1 bins
  - Mel filterbank: HTK formula, triangle peak = 1 ("tepe1"), edges equally
    spaced in Mel between fmin_hz and fmax_hz
  - log: natural log of (Mel power + log_epsilon for the band count)
  - MFCC: orthonormal DCT-II of the log-Mel rows, first mfcc_katsayi kept
"""
import pathlib
import sys

import numpy as np
from scipy.fft import dct
from scipy.signal import get_window

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ayarlar  # noqa: E402


def mel_matrisi(ayar, bant):
    """(bant, fft_boyutu // 2 + 1) HTK triangle weights, peak 1."""
    oz = ayar["oznitelik"]
    if oz["mel_formulu"] != "htk" or oz["mel_normalizasyon"] != "tepe1":
        raise ValueError("Yalnızca HTK + tepe1 tanımlı (K-11).")
    sr, n_fft = ayar["ses"]["ornekleme_hz"], oz["fft_boyutu"]
    kutu_hz = np.arange(n_fft // 2 + 1) * sr / n_fft
    alt = ayarlar.hz_to_mel(oz["fmin_hz"], "htk")
    ust = ayarlar.hz_to_mel(oz["fmax_hz"], "htk")
    kenar = np.array([ayarlar.mel_to_hz(m, "htk") for m in np.linspace(alt, ust, bant + 2)])
    w = np.zeros((bant, kutu_hz.size))
    for b in range(bant):
        sol, tepe, sag = kenar[b], kenar[b + 1], kenar[b + 2]
        yukselen = (kutu_hz - sol) / (tepe - sol)
        dusen = (sag - kutu_hz) / (sag - tepe)
        w[b] = np.maximum(0.0, np.minimum(yukselen, dusen))
    return w


def mel_guc(x_int16, ayar, bant, kaydirma_ms):
    """Mel power per frame, shape (frames, bant). x is int16-scale (any dtype)."""
    oz = ayar["oznitelik"]
    x = np.asarray(x_int16, dtype=np.float64) / ayar["ses"]["olcek_boleni"]
    cerceve = oz["cerceve_ornek"]
    kaydirma = round(kaydirma_ms * ayar["ses"]["ornekleme_hz"] / 1000)
    sayi = (len(x) - cerceve) // kaydirma + 1
    idx = np.arange(cerceve)[None, :] + kaydirma * np.arange(sayi)[:, None]
    pencere = get_window(oz["pencere_fonksiyonu"], cerceve, fftbins=True)
    spektrum = np.fft.rfft(x[idx] * pencere, n=oz["fft_boyutu"], axis=1)
    return (np.abs(spektrum) ** 2) @ mel_matrisi(ayar, bant).T


def log_epsilon(ayar, bant):
    deger = ayar["oznitelik"]["log_epsilon"]
    return deger[f"b{bant}"] if isinstance(deger, dict) else deger


def logmel(x_int16, ayar, bant, kaydirma_ms):
    if ayar["oznitelik"]["log_turu"] != "ln":
        raise ValueError("Yalnızca doğal log tanımlı.")
    return np.log(mel_guc(x_int16, ayar, bant, kaydirma_ms) + log_epsilon(ayar, bant))


def mfcc(x_int16, ayar, bant, kaydirma_ms):
    katsayi = ayar["oznitelik"]["mfcc_katsayi"]
    return dct(logmel(x_int16, ayar, bant, kaydirma_ms), type=2, norm="ortho", axis=1)[:, :katsayi]
