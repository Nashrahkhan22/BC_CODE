# BC_CODE — Tri-modal breast cancer classification (mammography, ultrasound, histopathology)

Code for the manuscript *"Breast Cancer Classification using Explainable Weighted Deep Learning Features from Multimodal Branches"*
(N. Khan, S. Masood, S. Batool), submitted to *Diagnostics* (MDPI), manuscript diagnostics-4381411, revised version.

| File | Content |
|---|---|
| `BC_pipeline.ipynb` | Complete pipeline as a Google Colab notebook (one heading per section) |
| `BC_pipeline.py` | The same code as a plain Python file (easy to read on GitHub) |
| `requirements.txt` | Python packages |

## Data (public, de-identified)
| Modality | Dataset | Use |
|---|---|---|
| Mammography (MG) | CBIS-DDSM, mass ROI images (1,696 images, 892 patients) | train / validation / test |
| Mammography (MG) | CDD-CESM, low-energy images with radiologist outlines (309 images, 157 patients) | training only |
| Ultrasound (US) | BUSI, BUS_UCLM, BUS_UC (1,722 images) | train / validation / test |
| Histopathology (HP) | BreakHis, 40×–400× (7,909 images) | train / validation / test |

Download each dataset from its original source (see the references in the paper) into Google Drive under
`MyDrive/datasets/`. All splits are made at **patient level**: every image of a patient is in exactly one of the
training, validation or test sets. CDD-CESM patients are used for training only.

## Sections of the pipeline and what they produce in the paper
| # | Section | Paper |
|---|---|---|
| 0 | Reproducibility settings (fixed seeds, deterministic cuDNN) | – |
| 1 | Dataset catalogs and patient-level split (US, HP) | Sections 3.1–3.2 |
| 2 | Ultrasound preprocessing and DenseNet-121 training | Table 8, Fig. 4 |
| 3 | Histopathology preprocessing, DANN domain analysis, DenseNet-121 + DANN training | Table 8, Figs. 7–9, 12, 19–20 |
| 4 | Backbone comparison on 10% of the data; DANN ablation | Tables 10, 15 |
| 5 | Mammography: CBIS-DDSM catalog, patient-level split, preprocessing | Tables 3, 5–7, Fig. 5 |
| 6 | Mammography: CDD-CESM added to training; DenseNet-121 ensemble (3 seeds) | Fig. 6 |
| 7 | Mammography: CC+MLO combination; error review | Table 14 (MG) |
| 8 | Mammography Grad-CAM++ | Figs. 17–18 |
| 8b | Ultrasound Grad-CAM++ | Figs. 15–16 |
| 9 | Feature-level fusion with attention | Fig. 10 |
| 10 | Decision-level fusion, confidence intervals, unimodal confusion matrices | Tables 13, 14, 16, Supplementary Table S1, Figs. 11, 13, 14 |
| 11 | Inference time and model size | Table 12 |

Run the notebook in Google Colab (GPU runtime), section by section, from top to bottom. Each section reads its inputs
from and writes its outputs to Google Drive (`MyDrive/Splits/...`), so sections can also be run individually once the
earlier outputs exist.

## Reproducibility
* Random seeds are fixed (Section 0; mammography ensemble seeds 42, 43, 44; fusion and backbone comparison seed 42).
* Decision thresholds, fusion weights and model choices are fixed on the **validation** set only; each test set is evaluated once.
* The trained model weights (DenseNet-121 checkpoints, about 31 MB each) and the patient-level split files are available at:
  **https://doi.org/10.5281/zenodo.24570092** (Zenodo; unzip so that the folder `Splits` is at Google Drive `MyDrive/Splits`, then run Sections 7–11 of `BC_pipeline.ipynb`)
  With these files, Sections 7–11 reproduce the reported test results exactly without retraining.
  Retraining from scratch on a different GPU or library version may give slightly different numbers, because some GPU
  operations are not bit-exact.

## License
See `LICENSE`.
