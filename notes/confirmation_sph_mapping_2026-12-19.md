# SPH label mapping, frozen before the label columns of metadata.csv are read

Amendment 1 to `confirmation_sph_frozen_2026-12-19.md`, written 2026-12-19 09:58 +0300. Sources: `code.csv` (the statement dictionary, 44 primary statements and 15 modifiers) and `rule.pdf` (translation rules from the Chinese statements). `metadata.csv` has not been downloaded or opened when this is written.

## Parsing

A record's statement field is split at ";" into statements; inside a statement, "+" separates the primary code from its modifiers. A class is positive when one of its primary codes occurs; modifiers are ignored. Any code not in the table below leaves all classes untouched.

## Class map (classes of `labels.py`)

| Class | SPH primary codes | Note |
|---|---|---|
| AF | 50 | |
| AFL | 51 | |
| IAVB | 82 | "prolonged PR" and "first-degree AV block" both map to 82 in rule.pdf |
| RBBB | 106 | complete RBBB |
| IRBBB | 105 | |
| LBBB | 104 | |
| LAnFB | 101 | |
| LQRSV | 125 | low voltage |
| LQT | 148 | |
| PAC | 30, 31 | atrial premature complexes incl. non-conducted |
| PVC | 60 | |
| SB | 22 | |
| STach | 21 | |
| SA | 23 | |
| TAb | 147 | T-wave abnormality; ST-T change 146 is NOT mapped, because the Challenge code 164934002 is T-wave abnormality only |
| TInv | 147 with modifier 367 | the one class that reads a modifier |
| STD | 145 with modifier 362 | |
| STE | 145 with modifier 363 | |
| NSR | see below | |
| NSIVCB, PR | none | not evaluable on SPH |

## NSR

rule.pdf lists "sinus rhythm" as code 20, but code.csv does not contain code 20, so the released labels may not carry it.
- If code 20 occurs in at least 30 records, NSR = code 20.
- Otherwise NSR is derived: positive when the record has none of the non-sinus or rate-qualified rhythm statements 21, 22, 50, 51, 54 and no ventricular preexcitation 108. This approximates the Challenge reading of NSR, sinus rhythm at normal rate; sinus arrhythmia 23 may co-occur, as in the Challenge databases. The derived label is reported as derived, and H1 is then read with it; a sensitivity analysis drops NSR and reports the share carried by SB alone.

## Fixed consequences for H1

H1 uses whichever NSR results from the rule above. Which branch applied is reported. No other mapping is tried for the confirmatory test; alternatives are sensitivity analyses.
