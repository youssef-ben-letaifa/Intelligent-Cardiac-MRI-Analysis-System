# Data card: ACDC (primary) and M&Ms (optional)

## 1. ACDC (Automated Cardiac Diagnosis Challenge)

- **Source:** University Hospital of Dijon, France; CREATIS / INSA Lyon (`https://www.creatis.insa-lyon.fr/Challenge/acdc/`).
- **License and terms:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (`CC BY-NC-SA 4.0`), strictly for non-commercial scientific research. Not redistributed in this repository.
- **Mandatory citation:** O. Bernard et al., "Deep Learning Techniques for Automatic MRI Cardiac Multi-structures Segmentation and Diagnosis: Is the Problem Solved?", *IEEE Transactions on Medical Imaging*, vol. 37, no. 11, pp. 2514-2525, Nov. 2018. `https://doi.org/10.1109/TMI.2018.2837502`
- **Cohort size and subgroups:** `150` patients (`300` annotated 3D ED/ES volumes), balanced across 5 clinical groups (`30` patients each: `NOR` normal, `MINF` previous myocardial infarction, `DCM` dilated cardiomyopathy, `HCM` hypertrophic cardiomyopathy, `RV` abnormal right ventricle).
- **Splits used in CardioQuant (strictly patient-level):**
  - `dev` (`ACDC database/training/`): `100` patients (`patient001`–`patient100`, `20` per group). Used for baseline profiling, 5-fold patient-level CV, and MA-QC calibration.
  - `test` (`ACDC database/testing/`): `50` patients (`patient101`–`patient150`, `10` per group). Locked held-out evaluation cohort.
- **Geometry and metadata verified locally:**
  - Orientation: `('L', 'P', 'S')` across all `300` ED/ES volumes.
  - In-plane shape range: `(154, 224)` to `(428, 512)`. `12` volumes (`6` patients) exceed `256` px on at least one axis.
  - Voxel spacing: `0.703`–`1.953` mm in-plane; `5.0`–`10.0` mm through-plane (median `10.0` mm).
  - Frame indices: `ED` in `{1, 4}` (`training`) and `{1}` (`testing`); `ES` in `[6, 16]` (`training`) and `[6, 15]` (`testing`).
- **Ground-truth labels:** `0`: background, `1`: RV cavity, `2`: LV myocardium, `3`: LV cavity. Remapped at the CardioQuant `io` boundary to canonical `{0: BG, 1: LV, 2: MYO, 3: RV}`.
- **Limitations:** Single clinical centre (Dijon), Siemens 1.5T/3T scanners only, ground-truth masks available only at ED and ES rather than across all `12`–`35` cine frames.

## 2. M&Ms (Multi-Centre, Multi-Vendor and Multi-Disease CMR) — optional external adapter

- **Source:** Universitat de Barcelona (`https://www.ub.edu/mnms/`).
- **Citation:** V. M. Campello et al., *IEEE Transactions on Medical Imaging*, vol. 40, no. 12, pp. 3543-3554, 2021. `https://doi.org/10.1109/TMI.2021.3090082`
- **Access status:** Not bundled or staged locally; requires manual challenge registration and data-use agreement. CardioQuant provides a manifest/path check that errors clearly when M&Ms files are absent.
