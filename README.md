# DHF-Net: code and split manifest

Code and data split for the paper *DHF-Net: A Dual Heterogeneous Fusion Network for Cotton and Wheat Disease Classification on a Leakage-Audited Multi-Source Benchmark*.

## Contents

| Path | What it is |
|---|---|
| `data/dhf_net_split_manifest.csv` | One row per image of the final dataset (34,484 rows): file name, crop, class, train/val/test partition, source dataset, duplicate-family ID, whether the file is a source-augmented copy, SHA-256. Column description in `data/MANIFEST_README.txt`. |
| `scripts/prepare_clean_dataset.py` | Builds the clean dataset from the public source datasets (duplicate and contamination removal, group-aware 60/20/20 split). |
| `scripts/finalize_audit.py` | Final duplicate audit (EXIF-aware 8-way perceptual hash) and check that no duplicate family crosses partitions. |
| `notebooks/01_main_experiments_and_baselines.ipynb` | DHF-Net, EfficientNetB0 and other baselines on the main split; ablations. |
| `notebooks/02_training_seeds_long_runs_baselines.ipynb` | Five seeds, long runs, baselines (DenseNet201, EfficientNetB2, EfficientNetB3, MobileNetV2). |
| `notebooks/03_source_heldout_cotton.ipynb` | Source-held-out test on cotton (SAR-CLD-2024, Ripon, Agarwal). |
| `notebooks/04_external_wheat_tests.ipynb` | External wheat tests (John Innes Centre and Bangladesh datasets) and the near-duplicate check. |
| `dhf_architecture_diagram.png` | Architecture figure. |

## Data

The images are not redistributed here. They come from public datasets (see the paper's references): the Mendeley Data cotton datasets (Ripon et al., Agarwal, Bishshash et al. SAR-CLD-2024), the NWRD wheat dataset, and the Kaggle Wheat Plant Diseases and Wheat Leaf datasets. External tests: John Innes Centre wheat images (Zenodo, DOI 10.5281/zenodo.7573133) and the Bangladesh wheat disease dataset (Mendeley Data, DOI 10.17632/5gc7hwydwg.1). The manifest lists the exact files and their partitions, so the split can be reproduced.

## Environment

Python 3.13, TensorFlow/Keras 2.21, trained on a Kaggle GPU (NVIDIA Tesla T4). Input size 256 x 256. Seeds 1 to 5 for the main comparison.

## Notes

* The notebooks were run on Kaggle and back up results to Google Drive through rclone. Set your own folder in `DRIVE_ROOT_FOLDER_ID` (`YOUR_DRIVE_FOLDER_ID` is a placeholder) and add your own `RCLONE_CONF` Kaggle secret, or turn the backup off.
* Notebook outputs were removed. The numbers are in the paper.

## Citation

Please cite the paper (reference to be added after publication).

## Licence

Add a licence before publishing (for example MIT for the code and CC BY 4.0 for the manifest).
