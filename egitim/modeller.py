"""Candidate model family for Makale 1 (DS-CNN, Aşama 3).

Purpose: the single definition of the model architectures, used both for the
untrained pre-screening on the board (rastgele_model.py) and for training.
Structure (rehber 6.3):
  Conv 3x3, `genislik` filters, stride 2, BN, ReLU
  `derinlik` x [Depthwise 3x3, BN, ReLU, Pointwise 1x1 `genislik`, BN, ReLU]
  Global average pooling -> Dense(sinif) -> Softmax
BatchNorm layers are folded into the convolutions by the TFLite converter.
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers


def ds_cnn(giris_sekli, sinif, derinlik, genislik, ad=None):
    girdi = layers.Input(shape=(*giris_sekli, 1), name="oznitelik")
    x = layers.Conv2D(genislik, 3, strides=2, padding="same", use_bias=False)(girdi)
    x = layers.ReLU()(layers.BatchNormalization()(x))
    for _ in range(derinlik):
        x = layers.DepthwiseConv2D(3, padding="same", use_bias=False)(x)
        x = layers.ReLU()(layers.BatchNormalization()(x))
        x = layers.Conv2D(genislik, 1, padding="same", use_bias=False)(x)
        x = layers.ReLU()(layers.BatchNormalization()(x))
    x = layers.GlobalAveragePooling2D()(x)
    cikti = layers.Softmax()(layers.Dense(sinif)(x))
    return tf.keras.Model(girdi, cikti, name=ad or f"dscnn_d{derinlik}_w{genislik}")


def dagitim_parametre_sayisi(model):
    """Parameters that reach the board: conv/dense weights and the biases the
    converter creates when folding BatchNorm (one per output channel)."""
    toplam = 0
    for katman in model.layers:
        if isinstance(katman, layers.DepthwiseConv2D):
            sekil = tuple(katman.kernel.shape)  # (kh, kw, kanal, carpan)
            toplam += int(np.prod(sekil)) + sekil[2] * sekil[3]
        elif isinstance(katman, layers.Conv2D):
            toplam += int(np.prod(tuple(katman.kernel.shape))) + katman.filters
        elif isinstance(katman, layers.Dense):
            toplam += int(np.prod(tuple(katman.kernel.shape))) + katman.units
    return toplam
