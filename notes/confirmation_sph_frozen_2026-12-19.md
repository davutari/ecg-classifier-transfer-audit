# Confirmation on SPH: hypotheses frozen before the data are opened

Frozen 2026-12-19 09:55 +0300, before any SPH file other than the figshare metadata (file names, sizes, MD5, licence) was seen. Any change after this point is an amendment, dated and reported as such.

## Data

SPH, Shandong Provincial Hospital (Liu et al 2022, Scientific Data 9 272, doi:10.1038/s41597-022-01403-5), figshare collection 5779802, licence CC0: `records.tar.gz` 2 281 799 680 bytes, MD5 0beef976f54cf0a95fac9f45bb157950; `metadata.csv` MD5 8ef8e8789059a585c89c5302c7891909; `code.csv` MD5 9fafec6cc6e1ef8117e2964116654d05; `rule.pdf` MD5 8e84772f206d50f0e661c787cd4c905a. Stated content: 25 770 twelve-lead records of 24 666 patients, 500 Hz, AHA/ACC/HRS statements, patient identifier.

## What is fixed

- Models: the stored PTB-XL models, five seeds, unchanged; no retraining, no tuning on SPH. Thresholds, Platt scaling and conformal quantiles come from the PTB-XL validation fold as in the submitted analysis. Code state: SHA-256 over `code/src/*.py` = 326aa7387c79a53098ae631a8d76d25dd8cf668cbf0c510ec913a29187e80278 (before the SPH loader is added; the loader only reads and resamples).
- Primary model: three-expert fusion without the neighbour components (arm `ablation_experts`), mean logit of the five seeds. Comparators: ResNet1D ensemble, stacked LightGBM ensemble, the full model (arm `cls_ml`).
- Preprocessing: as for the Challenge 2021 databases (resampling to 100 Hz, same filters and features). Records that fail preprocessing are excluded and counted.
- Label mapping: AHA statement codes are mapped to the classes of `labels.py` by the statement definitions in `code.csv` and `rule.pdf` only. The mapping is written and frozen in a dated file BEFORE the label columns of `metadata.csv` are read. Classes enter the analysis when they have at least 30 positives, as before.
- Statistics: every interval is a patient-cluster bootstrap, 2 000 replicates, 95%. The four tests below are one family, Holm-corrected at 0.05.

## Hypotheses

- H1, label convention. In the primary model, NSR and SB together carry at least 40% of the summed class-wise ECE on SPH. Test: lower bound of the 95% interval of the share above 0.40. Prediction behind it: SPH labels sinus bradycardia from 60 bpm, unlike PTB-XL, so records at 50-60 bpm are labelled SB and predicted NSR. Descriptive, not tested: the share of 50-60 bpm records labelled SB.
- H2, conformal coverage. Label-conditional Mondrian sets at alpha = 0.1 calibrated on PTB-XL give macro positive coverage below 0.85 on SPH. Test: upper bound of the 95% interval below 0.85. Reported with the uncertain and empty shares.
- H3, local recovery. With 500 labelled SPH records drawn by patient, all other patients held out, local Platt scaling lowers macro ECE of the primary model by at least 30% relative to no adaptation. Test: lower bound of the interval of the relative reduction above 0.30; five seeds x five repetitions, interval over patients of the held-out set.
- H4, fusion vs network. The primary model has higher macro AUROC than the ResNet1D ensemble on SPH. Test: lower bound of the paired interval of the difference above 0.

Secondary, no test: the full model minus the primary model in macro AUROC (expected within +-0.005), common-class analysis, results per class, the record-level vs patient-level width of the intervals.

## What follows from the outcome

Each hypothesis that holds is reported as confirmed on an independent database; each that fails is reported as not confirmed, in the abstract as well, and the corresponding claim of the paper is weakened to what the five reused databases show.
