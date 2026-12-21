# External Validation of 12-Lead ECG Classifiers Across Six Databases: Calibration Loss and Recovery with Local Labels

Code for the paper of the same title by Davut Ari, Bitlis Eren University.

Three classifiers of different kinds, a one-dimensional ResNet on the signals, LightGBM and a Kolmogorov-Arnold
network on 174 handcrafted features, and their fusion by a per-class logistic meta-model are trained once on PTB-XL at
100 Hz and evaluated without retraining on five databases of the PhysioNet/Computing in Cardiology Challenge 2021 and
on SPH, a confirmation database whose four hypotheses and label mapping were frozen and hashed before its records and
labels were read. The audit separates what transfers, the ranking of records, from what does not, the calibration of
the probabilities and the coverage of label-conditional prediction sets, and measures what a small labelled sample of
the target database recovers.

## Data

The data are public and are not redistributed here.

| Data | Source | Location expected by the scripts |
|---|---|---|
| PTB-XL 1.0.3 | https://physionet.org/content/ptb-xl/1.0.3/ | `data/raw/ptbxl/<release folder>/ptbxl_database.csv` and the 500 Hz records |
| Challenge 2021 training set 1.0.3 | https://physionet.org/content/challenge-2021/1.0.3/ | `data/raw/challenge2021/training/<source>/`, written by `python download_challenge2021.py` |
| SPH | https://doi.org/10.6084/m9.figshare.c.5779802.v1 | `data/raw/sph/`: `records/` from `records.tar.gz`, `metadata.csv`, `code.csv` |

`data/processed/excluded.csv` lists the 423 external records removed as duplicates; `duplicate_audit.py` writes it
again from the processed signals, and `results/duplicate_audit.csv` lists the 433 duplicate pairs.

## Environment

Python 3.10.4 with the versions in `requirements.txt`; torch is the CPU build. Run the scripts from `code/src`; each
finds the repository root from its own location. The runs of the paper used a laptop with an Intel Core i7-5700HQ
processor at 2.70 GHz, 16 GB of memory and Windows 10, without a GPU.

## Pipeline

Seeds are 0 to 4. Steps that touch SPH need the environment variable `ECG_CONFIRMATION=1`; without it the scripts
leave SPH out, so the outputs of the other databases cannot change when SPH is added.

1. Signals and features: `python preprocess.py`, `python duplicate_audit.py`, `python features.py`, then
   `python preprocess.py --sources sph` and `python features.py --sources sph`.
2. Experts, for every seed k: `python train_resnet.py --seed k`, `python train_classic.py --model lgbm --seed k`,
   `python train_kan.py --seed k`.
3. Fusion, the model of the paper: `python cls_ml.py --seeds 0 1 2 3 4 --experts resnet1d lgbm kan --components
   --name ablation_experts`. The empty `--components` leaves out every neighbour and novelty input, so the meta-model
   sees only the three standardised expert logits.
4. Comparators named in the frozen confirmation file: `python train_stack.py --seed k` for every seed,
   `python anomaly.py --methods iforest mahalanobis` and `python cls_ml.py --seeds 0 1 2 3 4`, the full model with
   every component.
5. Metrics and prediction sets: `python evaluate.py --arm resnet1d lgbm kan ablation_experts` and
   `python conformal.py --arm ablation_experts`.
6. Confirmation: `ECG_CONFIRMATION=1 python sph_predict.py` applies the stored models to SPH and checks that every
   refitted model reproduces its stored outputs; `ECG_CONFIRMATION=1 python sph_confirm.py` runs the four frozen tests.
7. Prediction sets with an untouched calibration half and the sensitivity analyses:
   `ECG_CONFIRMATION=1 python conformal_split.py`, `ECG_CONFIRMATION=1 python cluster_sensitivity.py`,
   `python mapping_sensitivity.py` and `ECG_CONFIRMATION=1 python common_classes.py`.
8. Labelled local samples: `python local_learning.py --arm ablation_experts --fold_memory --tune_k --methods none
   platt linear memory knn lgbm --n 100 200 500 1000 2000 --out local_learning_matched.csv`.
9. Tables and figures of the paper: `ECG_CONFIRMATION=1 python audit_tables.py` and
   `ECG_CONFIRMATION=1 python audit_figures.py`.

The docstring of each script names its inputs and outputs. Everything that is tuned is fitted on the PTB-XL
validation fold, fold 9, or on a labelled sample of the target database where the local analyses say so; no label of a
target database enters any other step.

## Released results

- `results/predictions/<arm>/seed<k>.npz`: the logits of every seed for the validation fold, the PTB-XL test fold, the
  five Challenge databases and SPH, float32 as stored, one array per set with one column per class in the order of
  `labels.CLASSES`; the arms are `resnet1d`, `lgbm`, `kan` and `ablation_experts`, the fusion. The validation logits of
  the fusion are out-of-fold. `results/predictions/records.csv` gives the record of every row.
- `results/experiments/<arm>/`: metrics per class and set, and the prediction sets along the miscoverage grid.
- `results/`: the result files that `audit_tables.py` and `audit_figures.py` read, the SPH tests
  (`sph_confirmation.*`) and the reproduction check of the stored models (`sph_reproduction_check.csv`).

## Confirmation files

`notes/confirmation_sph_frozen_2026-12-19.md` holds the four hypotheses on SPH, frozen at 09:55 +0300 on 19 December
2026 before the SPH records and labels were downloaded; `notes/confirmation_sph_mapping_2026-12-19.md` holds the label
mapping, frozen at 09:58 before the metadata file was downloaded. Both are released byte for byte;
`notes/confirmation_sph_frozen_2026-12-19.sha256` gives their SHA-256 hashes.

## Licence and citation

MIT licence; see `LICENSE`. Please cite the paper; until it is published, cite this repository with `CITATION.cff`.
