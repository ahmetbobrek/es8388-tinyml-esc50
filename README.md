# Resource-constrained environmental sound classification on the ESP32-A1S

Code, raw results and firmware accompanying the article *"Resource-constrained environmental sound classification on a microcontroller: memory and latency limits on the ESP32-A1S"* (submitted to *Internet of Things*, Elsevier).

Comments in the code and some file names are in Turkish.

## Contents

| Path | Content |
| --- | --- |
| `egitim/` | Python code: data preparation, feature extraction, candidate screening, nested cross-validation training, INT8 PTQ, analysis |
| `deney/ayarlar.toml` | Single settings file (windowing, features, candidate grid, board limits) |
| `deney/esc50_manifest.csv` | ESC-50 file list, folds and labels (the dataset itself is not redistributed) |
| `deney/veri_dogrulama.json` | ESC-50 revision and SHA-256 checks |
| `deney/onelme/` | Per-candidate memory and latency screening (96 candidates) |
| `deney/egitim_v2/` | Raw nested-CV results (`sonuclar_*.jsonl`) and per-fold selections (`secim_dis*.json`, `*_refa.json`) |
| `deney/ptq_v2/` | INT8 post-training quantization results |
| `deney/kart_v2/` | On-board results for the final model |
| `deney/tarif_dogrulama/` | Recipe-verification runs |
| `firmware/esp32_a1s_son_model/` | Final-model firmware (ESP-IDF, TFLite Micro) and its board log |
| `firmware/esp32_a1s_tflm_bench/`, `firmware/esp32_a1s_feature_bench/` | Latency/memory benchmarks and logs |
| `modeller/` | Final INT8 `.tflite` models (3 seeds) of `logmel_b32_h20_d4_w128` |

Result files are named per machine (`DESKTOP-…`, `LAPTOP-…`) because the runs were distributed over several computers.

## Reproduction

1. `pip install -r egitim/requirements.txt -r egitim/requirements-model.txt`
2. Download ESC-50 (revision recorded in `deney/veri_dogrulama.json`) into `data/` and run `python egitim/veri_hazirla.py`.
3. `python egitim/ayarlar.py` checks the settings.
4. Screening, training and quantization: `egitim/onelme_olc.py`, `egitim/egitim_calistir.py`, `egitim/ptq.py`, `egitim/ptq_son.py`.
5. Tables and figures: `egitim/rapor.py`, `egitim/refa_ozet.py`, `egitim/sekil_odunlesim.py`.
6. Firmware: ESP-IDF 5.5.x with `esp-tflite-micro` and `esp-dsp` (see each `dependencies.lock`); build with `idf.py` in the firmware folder.

## Data

ESC-50 (CC BY-NC 4.0, Piczak) is not included. Only the manifest and checksums are provided.

## License

Code and results: MIT (see `LICENSE`).

## Citation

Please cite the article and the archived release: https://doi.org/10.5281/zenodo.25442720 (v1.0.0). The DOI for all versions is https://doi.org/10.5281/zenodo.25442719.
