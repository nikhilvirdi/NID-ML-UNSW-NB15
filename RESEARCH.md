## Research and Experimental Findings

### Overview

The project began as a flawed Logistic Regression baseline on UNSW-NB15 and became a classical machine learning study under a chronological evaluation protocol. Two targets are modeled. Binary detection asks whether a flow is an attack (`Label`). Multiclass classification assigns one of ten classes in `attack_cat`: Normal, Analysis, Backdoor, DoS, Exploits, Fuzzers, Generic, Reconnaissance, Shellcode, or Worms.

Seven notebooks record the work. Notebook 01 is the frozen original and keeps its known flaws. Notebook 02 rebuilds the data pipeline. Notebook 03 adds baselines and leak-back ablations. Notebooks 04 to 06 compare decision trees, random forests, and gradient boosting on a validation slice. Notebook 07 evaluates the two selected models once on the held-out test period. Results from the original notebook and results from the clean pipeline come from different protocols and are not comparable. [Repository guide](README.md)

### Experimental Methodology

#### Data and partitions

UNSW-NB15 ships as four CSV files with 700,001, 700,001, 700,001, and 440,044 rows, 2,540,047 in total (the documentation states 2,540,044). Each flow has 49 features, a binary `Label`, and an `attack_cat` field. Strict deduplication on `BASE_FEATURES + attack_cat`, keeping the earliest row by `(Stime, Ltime, row_id)`, leaves 2,027,278 rows.

The primary split is chronological, on the deduplicated data sorted by `(Stime, Ltime, row_id)`. The cutoff is `T = 1424245609` (2015-02-18 07:46:49 UTC). A flow that starts before `T` and ends after it is purged from both sides. The check `max(train Ltime) < min(test Stime)` passes.

| Partition | Rule | Rows | `Label` mean |
|---|---|---:|---:|
| `chrono_train` | `Stime < T` and `Ltime < T` | 1,621,807 | 0.036841 |
| `chrono_test` | `Stime >= T` | 405,459 | 0.070717 |
| Purged | `Stime < T` and `Ltime >= T` | 12 | n/a |

Model selection uses a validation slice inside `chrono_train`, cut at `V = 1424235802` (2015-02-18 05:03:22 UTC), the `Stime` at position `int(0.85 * n)` of the sorted training rows. Notebooks 04 to 06 fit on `fit_train` and score on `val`. `chrono_test` is not read by those notebooks, and each asserts zero overlap with `chrono_test_row_ids.npy`.

| Partition | Rows | `Label` mean | Time range |
|---|---:|---:|---|
| `fit_train` | 1,378,514 | 0.029475 | `Stime` from 1421927377, `Ltime` up to 1424235801 |
| `val` | 243,280 | 0.078580 | `Stime` from 1424235802, `Ltime` up to 1424245608 |
| Purged | 13 | 0.000000 | `Stime` 1424235757 to `Ltime` 1424235834 |

Attack prevalence differs across the three periods (0.029475 in `fit_train`, 0.078580 in `val`, 0.070717 in `chrono_test`). A stratified random 80/20 split (1,621,822 train and 405,456 test rows) is used only in notebook 03, to show how much a random split flatters a model.

| Protocol | Fitting and evaluation |
|---|---|
| Chronological validation | Notebooks 04 to 06. Fit on `fit_train`, select on `val`. Multiclass results are reported on `val ALL` (243,280 rows) and `val UNAMBIGUOUS` (239,614 rows). |
| Final test | Notebook 07. Refit the preprocessor and both selected models on all of `chrono_train`, then score `chrono_test` once at a fixed threshold. No re-runs or tuning followed. |
| Random split | Notebook 03 only, as a contrast to the chronological split. |

#### Label ambiguity

Identical `BASE` feature vectors sometimes carry different attack labels. Two flags are saved in `data/processed/ambiguity_flags.pkl`. `ambiguous` marks rows whose 64-bit `BASE` hash is shared by more than one `attack_cat`. `cross_conflict_chrono` marks `chrono_test` rows whose `BASE` hash appears in `chrono_train` with a different `attack_cat`. On `chrono_test`, 3,848 rows are `ambiguous`, 122 are `cross_conflict_chrono`, and 3,848 carry either flag, which leaves 401,611 `UNAMBIGUOUS` rows. After strict deduplication, 2,579 `BASE` groups (13,007 rows, 0.6416% of the deduplicated set) carry conflicting `attack_cat` labels, and 453 of those groups (907 rows, 0.0447%) mix `Normal` with an attack label.

#### Feature sets and preprocessing

`F0` is the `BASE` feature set: 42 raw columns (39 numeric, plus the categoricals `proto`, `state`, and `service`). `F1` is `F0` plus 52 one-hot columns derived from `dsport`, described in the F1 section below. Preprocessing fits on training rows only.

| Group | Columns | Transform |
|---|---|---|
| Skewed numeric (26) | `dur`, `sbytes`, `dbytes`, `dttl`, `sloss`, `dloss`, `Sload`, `Spkts`, `Dpkts`, `trans_depth`, `res_bdy_len`, `Sjit`, `Djit`, `Sintpkt`, `Dintpkt`, `tcprtt`, `synack`, `ackdat`, `is_sm_ips_ports`, `ct_state_ttl`, `ct_flw_http_mthd`, `is_ftp_login`, `ct_ftp_cmd`, `ct_src_dport_ltm`, `ct_dst_sport_ltm`, `ct_dst_src_ltm` | `log1p`, then `StandardScaler` (non-negative columns with absolute skew above 5 on train) |
| Other numeric (13) | `sttl`, `Dload`, `swin`, `dwin`, `smeansz`, `dmeansz`, `ct_srv_src`, `ct_srv_dst`, `ct_dst_ltm`, `ct_src_ltm`, `ct_ftp_cmd_present`, `ct_flw_http_mthd_missing`, `is_ftp_login_missing` | `StandardScaler` |
| Categorical (3) | `proto`, `state`, `service` | `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10, sparse_output=False, dtype=float32)`, 157 columns |

The processed `F0` matrix has 196 `float32` columns. The tree and boosting notebooks pass the numeric `F0` columns unscaled as `float32`, with the same 157 indicator columns. Missing-value handling: whitespace-only `ct_ftp_cmd` entries become `NaN`, a `ct_ftp_cmd_present` indicator is added, and `NaN` is filled with 0. `ct_flw_http_mthd` and `is_ftp_login` get `<col>_missing` indicators before their `NaN` values are filled with 0. `dsport` and `sport` are cast with `errors='coerce'`, which turns 304 and 8 values into `NaN`.

#### Metrics

Accuracy counts correct rows. Precision and recall for a class are TP/(TP + FP) and TP/(TP + FN), and F1 is their harmonic mean. Macro F1 gives each of the ten classes equal weight, and weighted F1 uses class support. For binary detection, positive means attack. ROC-AUC is the area under the ROC curve, PR-AUC is average precision, and the final test uses a fixed 0.5 threshold. Fit times are wall-clock seconds from single runs. Notebooks 06 and 07 report active compute time that excludes host sleep, and CPU seconds count all threads.

#### Reproduction record

Experiments ran on Windows in the project `.venv` with scikit-learn 1.9.1, pandas 3.1.1, NumPy 2.5.4, and joblib 1.6.0. Every model uses `random_state=42`. Feature matrices are `float32`. The raw CSVs and `data/processed/` are not stored in the repository. Run notebooks 02 to 07 in order from `notebooks/`. Notebook 01 is a frozen record and is not re-run.

```powershell
python -m pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/07_final_test.ipynb
python smoke_test.py
```

### Audit of the Original Notebook

The original notebook, frozen as `notebooks/01_baseline_flawed.ipynb`, is the starting point. The full audit report is kept in the local research workspace. The findings:

| Issue | Finding |
|---|---|
| Timestamp leakage | `Stime` and `Ltime` entered the model as numeric features and were standardized with the rest. |
| Endpoint addresses | `srcip` (43 unique values) and `dstip` (47) were one-hot encoded into the binary matrix. |
| High-cardinality ports | `sport` and `dsport` have 64,591 and 64,604 unique values. The binary processed matrix grew to 87,189 columns, against 410 in the multiclass matrix. |
| Missing `Normal` class | The multiclass task was filtered to `y_binary == 1`, leaving 321,283 attack-only rows. |
| Duplicates across splits | 480,633 exact duplicates (18.92% of 2,540,047) were retained. 112,149 of 508,010 test rows (22.1%) shared feature combinations with training rows (49,541 overlapping groups, no binary label conflicts). |
| Label conflicts | In the attack-only multiclass data, 2,004 groups carried conflicting labels (39,186 rows, 12.2% of 321,283). |
| Inflated baseline | Binary Logistic Regression reached 99.27% accuracy and 0.971 attack F1, against 87.35% for the Dummy baseline. `lbfgs` convergence was never checked. |
| Dates and ordering | The files span 2015-01-22, 2015-01-23, and 2015-02-18. Adjacent files overlap in `Stime` by 47, 30, and 25 seconds. Out-of-order adjacent pairs inside each file: 15.3817%, 14.4191%, 12.1336%, and 11.8829% for files 1 to 4. |
| Row count | The raw CSVs sum to 2,540,047 rows, three more than the documented 2,540,044. |
| Scaling | `StandardScaler` was applied without `log1p` to features with high skew (`dur` 590.04, `sbytes` 142.98, `Sjit` 47.65, `Djit` 98.45), and without `with_mean=False` on the sparse matrix. |
| `ct_ftp_cmd` | 1,429,879 whitespace values were imputed as the string "Unknown" and one-hot encoded, which lost the count ordering. |
| `is_ftp_login` | Declared binary but contains the values 2 (30 rows) and 4 (156 rows). |

Strict deduplication removes rows unevenly by class.

| Class | Before | After | Removed |
|---|---:|---:|---:|
| Normal | 2,218,764 | 1,938,854 | 12.62% |
| Generic | 215,481 | 18,860 | 91.25% |
| DoS | 16,353 | 5,502 | 66.35% |
| Exploits | 44,525 | 27,436 | 38.38% |
| Reconnaissance | 13,987 | 10,118 | 27.66% |
| Analysis | 2,677 | 2,033 | 24.06% |
| Backdoor | 2,329 | 1,881 | 19.24% |
| Fuzzers | 24,246 | 20,965 | 13.53% |
| Shellcode | 1,511 | 1,458 | 3.51% |
| Worms | 174 | 171 | 1.72% |
| **Total** | **2,540,047** | **2,027,278** | **20.19%** |

Under the strict key 512,769 rows are removed. Adding `dsport`, `stcpb`, and `dtcpb` to the key would remove 511,968.

### Clean Pipeline

Notebook 02 drops five identifiers from the features: `srcip`, `dstip`, `sport`, `Stime`, and `Ltime`. `Stime`, `Ltime`, `file_id`, and `row_id` stay as metadata. Three columns are held back as ablation candidates and excluded from `F0` and from the dedupe key: `dsport`, `stcpb`, and `dtcpb`.

Whitespace is stripped from labels, `Backdoors` (534 rows) is merged into `Backdoor`, and missing `attack_cat` values map to `Normal`. The `is_ftp_login` values outside the binary range (30 rows with 2 and 156 with 4) are left unchanged. The cleaned data and splits are saved under `data/processed/`: `cleaned_deduped.pkl` (2,027,278 rows by 51 columns), the chronological row-id arrays (1,621,807 train, 405,459 test, and 12 purged), and the random-split arrays.

### Baselines and Ablations

Notebook 03 fits Dummy and Logistic Regression baselines (`max_iter=1000`, `random_state=42`). Binary results are in `results/binary_ablations.csv`.

| Experiment | Split | Features | Columns | Iterations | Fit (s) | ROC-AUC | PR-AUC | Precision | Recall | F1 | Accuracy |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0c | chrono | Dummy (most frequent) | 0 | n/a | 0.19 | 0.500000 | 0.070717 | 0.000000 | 0.000000 | 0.000000 | 0.929283 |
| B0r | random | Dummy (most frequent) | 0 | n/a | 0.18 | 0.500000 | 0.043618 | 0.000000 | 0.000000 | 0.000000 | 0.956382 |
| B1 | chrono | F0 | 196 | 104 | 82.47 | 0.995646 | 0.953429 | 0.822816 | 0.922680 | 0.869891 | 0.980481 |
| B2 | random | F0 | 196 | 114 | 96.37 | 0.998134 | 0.958749 | 0.852528 | 0.908736 | 0.879735 | 0.989163 |
| B3 | chrono | F0 + `stcpb`, `dtcpb` | 198 | 100 | 90.33 | 0.995577 | 0.952677 | 0.821799 | 0.921424 | 0.868765 | 0.980314 |
| B4 | chrono | F0 + `dsport` top 50 | 248 | 81 | 85.34 | 0.997140 | 0.970500 | 0.895422 | 0.887490 | 0.891438 | 0.984714 |
| B5 | chrono | F0 + `dsport` range | 200 | 94 | 89.42 | 0.995620 | 0.953979 | 0.824191 | 0.922296 | 0.870488 | 0.980592 |
| B6 | chrono | F0 + `Stime` | 197 | 95 | 73.17 | 0.995593 | 0.952720 | 0.821459 | 0.922017 | 0.868838 | 0.980314 |
| B7 | chrono | F0 + `srcip`, `dstip` | 280 | 86 | 50.23 | 0.996064 | 0.952273 | 0.813379 | 0.926167 | 0.866117 | 0.979751 |
| B8 | random | F0 + `Stime` | 197 | 78 | 33.19 | 0.998134 | 0.958586 | 0.852865 | 0.908227 | 0.879676 | 0.989163 |
| B9 | random | F0 + `srcip`, `dstip` | 283 | 169 | 145.98 | 0.998281 | 0.961428 | 0.856009 | 0.908284 | 0.881372 | 0.989335 |
| B10 | random | F0 + `Stime`, `srcip`, `dstip` | 284 | 223 | 110.31 | 0.998302 | 0.961997 | 0.857295 | 0.910376 | 0.883039 | 0.989481 |

All binary Logistic Regression fits converged. The Dummy accuracy (0.929 on the chronological test) shows how little accuracy says under this class imbalance. The random split scores higher than the chronological split on every `F0` metric (B2 against B1). On the chronological split, `stcpb`/`dtcpb`, `Stime`, and the IP addresses give no gain, and `dsport_top50` is the only addition that helps (PR-AUC 0.953429 to 0.970500).

Ten-class Logistic Regression on the chronological `F0` split is in `results/multiclass_summary.csv`.

| Model | Description | Eval set | Rows | Accuracy | Macro F1 | Weighted F1 | Iterations | Converged | Fit (s) |
|---|---|---|---:|---:|---:|---:|---:|---|---:|
| M0 | Dummy | ALL | 405,459 | 0.929283 | 0.096335 | 0.895220 | n/a | n/a | 1.52 |
| M0 | Dummy | UNAMBIGUOUS | 401,611 | 0.937900 | 0.096796 | 0.907845 | n/a | n/a | 1.52 |
| M1 | LR, unweighted | ALL | 405,459 | 0.963306 | 0.383816 | 0.959902 | 361 | yes | 5,704.72 |
| M1 | LR, unweighted | UNAMBIGUOUS | 401,611 | 0.970937 | 0.393938 | 0.968121 | 361 | yes | 5,704.72 |
| M2 | LR, balanced | ALL | 405,459 | 0.947215 | 0.432475 | 0.958207 | 1,000 | no | 968.60 |
| M2 | LR, balanced | UNAMBIGUOUS | 401,611 | 0.954805 | 0.447866 | 0.964770 | 1,000 | no | 968.60 |

Balanced weights raise macro F1 and lower accuracy. The balanced fit reached the 1,000-iteration cap without converging.

### Decision Tree

Notebook 04 runs six experiments on the validation slice. Results are in `results/dt_*.csv`.

#### D1: depth sweep

`criterion=gini`, `min_samples_leaf=1`.

| Experiment | Depth | Leaves | Fit (s) | Train PR-AUC | Val ROC-AUC | Val PR-AUC | Val F1 | Val accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D1_F0_d2 | 2 | 4 | 10.83 | 0.808823 | 0.987100 | 0.812505 | 0.844386 | 0.971190 |
| D1_F0_d4 | 4 | 11 | 13.89 | 0.890187 | 0.994739 | 0.908245 | 0.866303 | 0.975797 |
| D1_F0_d6 | 6 | 33 | 13.46 | 0.930452 | 0.996541 | 0.942453 | 0.881243 | 0.979612 |
| D1_F0_d8 | 8 | 77 | 17.05 | 0.947544 | 0.996726 | 0.953758 | 0.885302 | 0.980574 |
| D1_F0_d12 | 12 | 304 | 21.19 | 0.975126 | 0.995850 | 0.966590 | 0.899396 | 0.984947 |
| D1_F0_d16 | 16 | 848 | 14.33 | 0.985465 | 0.990303 | 0.949178 | 0.901034 | 0.984890 |
| D1_F0_d24 | 24 | 2,913 | 11.67 | 0.997317 | 0.965081 | 0.868179 | 0.897337 | 0.983994 |
| D1_F0_dNone | none | 5,038 | 12.56 | 0.999979 | 0.942278 | 0.802465 | 0.890289 | 0.982683 |
| D1_F1_d2 | 2 | 4 | 8.15 | 0.780016 | 0.987970 | 0.816003 | 0.878678 | 0.979596 |
| D1_F1_d4 | 4 | 13 | 17.04 | 0.862445 | 0.991782 | 0.875311 | 0.901359 | 0.984183 |
| D1_F1_d6 | 6 | 39 | 41.13 | 0.946378 | 0.996053 | 0.958135 | 0.904773 | 0.984623 |
| D1_F1_d8 | 8 | 108 | 51.70 | 0.968297 | 0.997736 | 0.971277 | 0.901478 | 0.985231 |
| D1_F1_d12 | 12 | 575 | 52.33 | 0.985661 | 0.994358 | 0.954114 | 0.911597 | 0.986238 |
| D1_F1_d16 | 16 | 1,626 | 52.79 | 0.993907 | 0.982889 | 0.906615 | 0.911220 | 0.986070 |
| D1_F1_d24 | 24 | 3,855 | 53.59 | 0.999712 | 0.955029 | 0.842034 | 0.903564 | 0.984873 |
| D1_F1_dNone | none | 4,615 | 52.60 | 0.999979 | 0.946762 | 0.820617 | 0.900535 | 0.984343 |

Validation PR-AUC peaks at depth 12 on `F0` and depth 8 on `F1`, then falls as training PR-AUC approaches 1. Unpruned trees (47 and 41 levels deep) overfit the fitting slice.

#### D2: split criterion

`F0`.

| Experiment | Criterion | Depth | Leaves | Fit (s) | Val ROC-AUC | Val PR-AUC | Val F1 | Val accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| D2_gini_d8 | gini | 8 | 77 | 23.31 | 0.996726 | 0.953758 | 0.885302 | 0.980574 |
| D2_gini_d16 | gini | 16 | 848 | 22.31 | 0.990303 | 0.949178 | 0.901034 | 0.984890 |
| D2_entropy_d8 | entropy | 8 | 78 | 14.32 | 0.996820 | 0.955811 | 0.881105 | 0.979587 |
| D2_entropy_d16 | entropy | 16 | 792 | 19.08 | 0.989544 | 0.946953 | 0.901969 | 0.984816 |

Gini and entropy differ by less than 0.003 in PR-AUC and by less than 0.005 in F1 at both depths.

#### D3: leaf size

`max_depth=None`, `gini`.

| Experiment | Min leaf | Leaves | Depth | Fit (s) | Train PR-AUC | Val ROC-AUC | Val PR-AUC | Val F1 | Val accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| D3_F0_leaf1 | 1 | 5,038 | 47 | 15.24 | 0.999979 | 0.942278 | 0.802465 | 0.890289 | 0.982683 |
| D3_F0_leaf5 | 5 | 2,737 | 41 | 11.93 | 0.996105 | 0.970403 | 0.893574 | 0.893889 | 0.983233 |
| D3_F0_leaf20 | 20 | 1,036 | 34 | 12.13 | 0.988636 | 0.992994 | 0.960440 | 0.899678 | 0.984236 |
| D3_F0_leaf100 | 100 | 281 | 23 | 9.28 | 0.979152 | 0.997818 | 0.974722 | 0.901707 | 0.984450 |
| D3_F0_leaf500 | 500 | 76 | 17 | 8.86 | 0.967597 | 0.997549 | 0.971127 | 0.896829 | 0.984166 |
| D3_F1_leaf1 | 1 | 4,615 | 41 | 26.29 | 0.999979 | 0.946762 | 0.820617 | 0.900535 | 0.984343 |
| D3_F1_leaf5 | 5 | 2,492 | 35 | 28.40 | 0.996929 | 0.970300 | 0.900345 | 0.903309 | 0.984816 |
| D3_F1_leaf20 | 20 | 940 | 27 | 18.11 | 0.990525 | 0.993340 | 0.967244 | 0.911291 | 0.986107 |
| D3_F1_leaf100 | 100 | 261 | 18 | 14.13 | 0.983300 | 0.998336 | 0.980879 | 0.915904 | 0.986892 |
| D3_F1_leaf500 | 500 | 76 | 13 | 11.99 | 0.974310 | 0.998133 | 0.978228 | 0.909072 | 0.985794 |

Leaf size is a stronger regularizer than depth. A minimum leaf of 100 gives the best validation PR-AUC on both feature sets, and the validation score at that setting is higher than the best depth-limited tree in D1.

#### D4: leak-back

`max_depth=16`, `min_samples_leaf=20`, `gini`.

| Experiment | Features | Columns | Leaves | Fit (s) | Val ROC-AUC | Val PR-AUC | Val F1 | Val accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| D4_F0 | F0 | 196 | 464 | 13.72 | 0.996782 | 0.968329 | 0.901462 | 0.984902 |
| D4_stcpb_dtcpb | F0 + `stcpb`, `dtcpb` | 198 | 469 | 15.28 | 0.996559 | 0.968536 | 0.903642 | 0.985252 |
| D4_F1 | F1 | 248 | 669 | 17.73 | 0.995995 | 0.971910 | 0.914826 | 0.986657 |
| D4_Stime | F0 + `Stime` | 197 | 459 | 13.68 | 0.996360 | 0.963230 | 0.883199 | 0.981811 |
| D4_srcip_dstip | F0 + `srcip`, `dstip` | 280 | 504 | 29.22 | 0.996357 | 0.959495 | 0.889996 | 0.982477 |
| D4_all_leaky | F0 + `stcpb`, `dtcpb`, `Stime`, `srcip`, `dstip`, `dsport` top 50 | 335 | 609 | 28.75 | 0.992104 | 0.917125 | 0.890762 | 0.982049 |

Tree results match the logistic regression ablations. `stcpb`/`dtcpb` change little, `Stime` and the IP addresses lower validation F1 by about 0.012 to 0.018, and the combined leaky set lowers PR-AUC the most. Only the port columns give a clear gain.

#### D5: multiclass

`max_depth=16`, `min_samples_leaf=20`, `gini`.

| Configuration | Features | Class weight | Eval set | Rows | Fit (s) | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|---:|---:|---:|---:|---:|
| D5_F0_None | F0 | none | ALL | 243,280 | 15.49 | 0.965377 | 0.547957 | 0.964248 |
| D5_F0_None | F0 | none | UNAMBIGUOUS | 239,614 | 15.49 | 0.977672 | 0.595062 | 0.975324 |
| D5_F0_balanced | F0 | balanced | ALL | 243,280 | 14.95 | 0.948886 | 0.533175 | 0.958324 |
| D5_F0_balanced | F0 | balanced | UNAMBIGUOUS | 239,614 | 14.95 | 0.960799 | 0.563444 | 0.968041 |
| D5_F1_None | F1 | none | ALL | 243,280 | 25.91 | 0.968436 | 0.580889 | 0.967215 |
| D5_F1_None | F1 | none | UNAMBIGUOUS | 239,614 | 25.91 | 0.980761 | 0.637971 | 0.978123 |
| D5_F1_balanced | F1 | balanced | ALL | 243,280 | 16.33 | 0.952257 | 0.567966 | 0.960921 |
| D5_F1_balanced | F1 | balanced | UNAMBIGUOUS | 239,614 | 16.33 | 0.964134 | 0.606150 | 0.970511 |

For a single tree, balanced class weights lower both accuracy and macro F1. `F1` scores above `F0` under both weightings.

#### D6: importance

On `F0`, impurity importance is dominated by `ct_state_ttl` (0.815286), followed by `ct_srv_dst` (0.039096), `ct_dst_sport_ltm` (0.033925), `sbytes` (0.022936), and `smeansz` (0.014781). Permutation importance on a 100,000-row validation subsample (average precision, three repeats) agrees on the leader: `ct_state_ttl` (0.828200 ± 0.000526), then `sttl` (0.194828 ± 0.002425), `dbytes` (0.099853 ± 0.002949), `dmeansz` (0.065685 ± 0.000709), and `sbytes` (0.057896 ± 0.000858).

### Random Forest

Notebook 05 uses `F0`. Binary results are in `results/rf_binary.csv`.

| Experiment | Trees | `max_features` | Fit (s) | Predict (s) | Val ROC-AUC | Val PR-AUC | Val F1 | Val accuracy |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| RF_ne50_mfsqrt | 50 | sqrt | 93.50 | 8.34 | 0.997833 | 0.978184 | 0.911653 | 0.986135 |
| RF_ne100_mfsqrt | 100 | sqrt | 201.76 | 8.84 | 0.998007 | 0.979297 | 0.912745 | 0.986329 |
| RF_ne200_mfsqrt | 200 | sqrt | see note | 4.65 | 0.998147 | 0.979901 | 0.913663 | 0.986493 |
| RF_ne50_mf0.3 | 50 | 0.3 | 63.17 | 1.09 | 0.997663 | 0.977822 | 0.911965 | 0.986172 |
| RF_ne100_mf0.3 | 100 | 0.3 | 127.04 | 1.97 | 0.998056 | 0.979257 | 0.913080 | 0.986370 |
| RF_ne200_mf0.3 | 200 | 0.3 | 244.01 | 3.80 | 0.998120 | 0.979744 | 0.914127 | 0.986555 |

The recorded wall-clock time for `RF_ne200_mfsqrt` (34,691.01 s) spans a stretch of host sleep and is not a fit time. All six configurations fit the training slice perfectly (training PR-AUC 1.0000) and land within about 0.002 of each other on validation PR-AUC. More trees give a small gain, and the two feature-subsampling rules perform about the same.

Multiclass runs use `RF_ne200_mfsqrt` settings.

| Configuration | Class weight | Eval set | Fit (s) | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---:|---:|---:|---:|
| RF_mc_ne200_mfsqrt_None | none | ALL | 127.74 | 0.967766 | 0.511195 | 0.965577 |
| RF_mc_ne200_mfsqrt_None | none | UNAMBIGUOUS | 127.74 | 0.980264 | 0.613094 | 0.978957 |
| RF_mc_ne200_mfsqrt_balanced_subsample | `balanced_subsample` | ALL | 134.73 | 0.967601 | 0.569653 | 0.967580 |
| RF_mc_ne200_mfsqrt_balanced_subsample | `balanced_subsample` | UNAMBIGUOUS | 134.73 | 0.979964 | 0.633742 | 0.978261 |

`balanced_subsample` raises macro F1 by 0.058 (`ALL`) and 0.021 (`UNAMBIGUOUS`) and leaves accuracy essentially unchanged. A single balanced tree loses accuracy under the same weighting (D5), so the forest keeps the gain from rare-class weighting at a much smaller cost.

### HistGradientBoosting

Notebook 06 uses `learning_rate=0.1`, `min_samples_leaf=100`, and `early_stopping=False`, because the built-in early stopping would draw a random validation split inside the training rows. Staged scores from `staged_predict_proba` give validation metrics at several iteration counts from one fit. Binary results (`max_iter=500`) are in `results/hgb_binary.csv`.

| Experiment | Features | Max leaves | Active fit (s) | Val ROC-AUC | Val PR-AUC | Val F1 | Val accuracy | Val precision | Val recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HGB_F0_leaf31 | F0 | 31 | 422.74 | 0.998244 | 0.980451 | 0.911532 | 0.986185 | 0.917400 | 0.905738 |
| HGB_F0_leaf63 | F0 | 63 | 473.77 | 0.998178 | 0.979760 | 0.908828 | 0.985741 | 0.913269 | 0.904431 |
| HGB_F1_leaf31 | F1 | 31 | 523.21 | 0.998524 | 0.983837 | 0.920471 | 0.987685 | 0.934411 | 0.906941 |
| HGB_F1_leaf63 | F1 | 63 | 545.45 | 0.998451 | 0.983103 | 0.917620 | 0.987188 | 0.927350 | 0.908092 |

Staged binary scores for `F0` with 31 leaves (`results/hgb_binary_staged.csv`):

| Iterations | Val ROC-AUC | Val PR-AUC | Val F1 | Val accuracy |
|---:|---:|---:|---:|---:|
| 100 | 0.998314 | 0.981209 | 0.911609 | 0.986308 |
| 200 | 0.998304 | 0.981163 | 0.913114 | 0.986489 |
| 300 | 0.998284 | 0.980954 | 0.912432 | 0.986366 |
| 500 | 0.998244 | 0.980451 | 0.911532 | 0.986185 |

Validation PR-AUC peaks at 100 to 200 iterations and declines slowly afterwards, so more iterations overfit. The smaller tree size (31 leaves) beats 63 leaves on both feature sets. Multiclass fits use 31 leaves, `max_iter=100`, and one tree per class per iteration. A 20-iteration benchmark took 232.39 s on `F1`, which implied roughly 97 minutes for 500 iterations, so the cap was lowered to 100. Results are in `results/hgb_multiclass.csv` and `results/hgb_mc_f0_balanced.csv`.

| Configuration | Features | Class weight | Eval set | Active fit (s) | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|---:|---:|---:|---:|
| HGB_mc_F1_leaf31_it100_None | F1 | none | ALL | 381.93 | 0.938922 | 0.315292 | 0.940671 |
| HGB_mc_F1_leaf31_it100_None | F1 | none | UNAMBIGUOUS | 381.93 | 0.951343 | 0.324502 | 0.953942 |
| HGB_mc_F1_leaf31_it100_balanced | F1 | balanced | ALL | 999.84 | 0.956318 | 0.639932 | 0.964106 |
| HGB_mc_F1_leaf31_it100_balanced | F1 | balanced | UNAMBIGUOUS | 999.84 | 0.968220 | 0.713417 | 0.973619 |
| HGB_mc_F0_leaf31_it100_balanced | F0 | balanced | ALL | 260.65 | 0.919369 | 0.530941 | 0.943909 |
| HGB_mc_F0_leaf31_it100_balanced | F0 | balanced | UNAMBIGUOUS | 260.65 | 0.930734 | 0.594374 | 0.953299 |

Without class weights the multiclass booster collapses on rare classes (macro F1 0.315 on `ALL`). With balanced weights on `F1` it reaches the highest macro F1 of any model tried, but on `F0` the same setting drops to 0.531. The `F1` result depends on the port columns.

### The F1 Leak-Back Ablation

`F1` adds 52 columns to `F0` (196 to 248): one-hot indicators for the 50 most frequent `dsport` values in the training slice, plus an `other` column for the remaining numeric ports and an `invalid` column for non-numeric or missing ports (49 rows in `fit_train`). The 50 retained ports include 27 well-known or registered service ports (0, 21, 22, 25, 53, 80, 110, 111, 135, 143, 179, 445, 514, 520, 860, 1512, 1669, 1723, 2627, 3260, 3306, 3354, 5060, 5190, 6881, 7395, 8089) and 23 high ports between 3775 and 61083. Each high port appears between 278 and 471 times in `fit_train`.

| Model | Metric | F0 | F1 |
|---|---|---:|---:|
| Logistic Regression, binary, chrono (B1 vs B4) | PR-AUC | 0.953429 | 0.970500 |
| | F1 | 0.869891 | 0.891438 |
| Decision tree, binary, leaf 100 (D3) | PR-AUC | 0.974722 | 0.980879 |
| | F1 | 0.901707 | 0.915904 |
| HGB, binary, 31 leaves, 500 iterations | PR-AUC | 0.980451 | 0.983837 |
| | F1 | 0.911532 | 0.920471 |
| Decision tree, multiclass (D5, unweighted) | Macro F1, `ALL` | 0.547957 | 0.580889 |
| | Macro F1, `UNAMBIGUOUS` | 0.595062 | 0.637971 |
| HGB, multiclass, balanced | Macro F1, `ALL` | 0.530941 | 0.639932 |
| | Macro F1, `UNAMBIGUOUS` | 0.594374 | 0.713417 |

`F1` improves validation scores in every model family. The gain comes from destination port identities specific to the UNSW-NB15 testbed, and the retained high ports are ephemeral, testbed-specific identifiers. These columns do not describe protocol-agnostic flow behavior and are unlikely to carry over to other networks. The headline models and the final test therefore use `F0` only, and `F1` stays in the record as a measured leak-back result. `chrono_test` was never scored with `F1`.

### Model Selection

Selection used the `F0` validation slice.

| Task | Model | Configuration | Val ROC-AUC | Val PR-AUC | Val F1 | Val accuracy |
|---|---|---|---:|---:|---:|---:|
| Binary | Decision tree | `D3_F0_leaf100` | 0.997818 | 0.974722 | 0.901707 | 0.984450 |
| Binary | Random forest | `RF_ne200_mfsqrt` | 0.998147 | 0.979901 | 0.913663 | 0.986493 |
| Binary | HistGradientBoosting | `HGB_F0_leaf31`, 200 iterations | 0.998304 | 0.981163 | 0.913114 | 0.986489 |

| Task | Model | Configuration | Eval set | Accuracy | Macro F1 | Weighted F1 | Fit (s) |
|---|---|---|---|---:|---:|---:|---:|
| Multiclass | Decision tree | `D5_F0_None` | `ALL` | 0.965377 | 0.547957 | 0.964248 | 15.49 |
| Multiclass | Decision tree | `D5_F0_balanced` | `ALL` | 0.948886 | 0.533175 | 0.958324 | 14.95 |
| Multiclass | Random forest | `balanced_subsample` | `ALL` | 0.967601 | 0.569653 | 0.967580 | 134.73 |
| Multiclass | HistGradientBoosting | balanced, 100 iterations | `ALL` | 0.919369 | 0.530941 | 0.943909 | 260.65 |
| Multiclass | Decision tree | `D5_F0_None` | `UNAMBIGUOUS` | 0.977672 | 0.595062 | 0.975324 | 15.49 |
| Multiclass | Decision tree | `D5_F0_balanced` | `UNAMBIGUOUS` | 0.960799 | 0.563444 | 0.968041 | 14.95 |
| Multiclass | Random forest | `balanced_subsample` | `UNAMBIGUOUS` | 0.979964 | 0.633742 | 0.978261 | 134.73 |
| Multiclass | HistGradientBoosting | balanced, 100 iterations | `UNAMBIGUOUS` | 0.930734 | 0.594374 | 0.953299 | 260.65 |

**Binary.** HistGradientBoosting leads on validation ROC-AUC and PR-AUC. Its F1 is within 0.001 of the random forest's, and the two are effectively tied. The decision to use boosting rests on the small margin in ranking quality, a saved model of 0.31 MB against 195.80 MB for the forest, and a staged score curve that peaks early, which allows a 200-iteration model. A tree that fits in about 9 seconds comes within 0.007 of its PR-AUC.

**Multiclass.** On `F0`, the random forest beats balanced HistGradientBoosting on accuracy, macro F1, and weighted F1 on both evaluation sets, and it fits in about half the time. The boosting model also over-predicts attacks: on `val ALL` its recall for `Normal` is 0.9358, against 0.9952 for the forest, so it flags about 6.4% of normal flows as attacks, against about 0.5%. The forest with `balanced_subsample` is selected.

### Final Test Results

Notebook 07 refit the `F0` preprocessor on all of `chrono_train` (1,621,807 rows) in 8.51 s, transformed `chrono_test` (405,459 rows), fit both models, and scored each once.

| Task | Model | Settings |
|---|---|---|
| Binary | `HistGradientBoostingClassifier` | `max_leaf_nodes=31`, `max_iter=200`, `learning_rate=0.1`, `min_samples_leaf=100`, `early_stopping=False`, `random_state=42` |
| Multiclass | `RandomForestClassifier` | `n_estimators=200`, `max_features="sqrt"`, `class_weight="balanced_subsample"`, `n_jobs=-1`, `random_state=42` |

#### Binary

At a fixed 0.5 threshold on `chrono_test`: ROC-AUC 0.998076, PR-AUC 0.977028, accuracy 0.986218, precision 0.904248, recall 0.900464, F1 0.902352. Attacks make up 7.0717% of the test rows.

| | Predicted Normal | Predicted Attack |
|---|---:|---:|
| True Normal | 374,052 | 2,734 |
| True Attack | 2,854 | 25,819 |

The detector raises 2,734 false alarms on 376,786 normal flows (0.73%) and misses 2,854 of 28,673 attacks (9.95%). Fit took 53.10 s active (409.66 s CPU) and prediction 2.15 s.

#### Multiclass

| Eval set | Rows | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| `ALL` | 405,459 | 0.9728 | 0.5854 | 0.9724 |
| `UNAMBIGUOUS` | 401,611 | 0.9805 | 0.6430 | 0.9790 |

Fit took 426.09 s active (2,354.44 s CPU) and prediction 4.19 s. Per-class precision, recall, and F1 (`results/final_test_per_class.csv`):

| Class | `ALL` P / R / F1 | `ALL` support | `UNAMBIGUOUS` P / R / F1 | `UNAMBIGUOUS` support |
|---|---|---:|---|---:|
| Analysis | 0.1425 / 0.5358 / 0.2252 | 614 | 0.2500 / 0.0056 / 0.0110 | 177 |
| Backdoor | 0.2158 / 0.3473 / 0.2662 | 622 | 0.8617 / 0.6532 / 0.7431 | 124 |
| DoS | 0.6756 / 0.2182 / 0.3299 | 1,737 | 0.7191 / 0.3030 / 0.4263 | 1,208 |
| Exploits | 0.8073 / 0.8535 / 0.8297 | 9,065 | 0.8130 / 0.9049 / 0.8565 | 8,483 |
| Fuzzers | 0.6368 / 0.4290 / 0.5127 | 6,617 | 0.6478 / 0.4685 / 0.5437 | 5,977 |
| Generic | 0.9672 / 0.8553 / 0.9078 | 6,281 | 0.9720 / 0.9318 / 0.9515 | 5,747 |
| Normal | 0.9898 / 0.9951 / 0.9924 | 376,786 | 0.9902 / 0.9952 / 0.9927 | 376,671 |
| Reconnaissance | 0.8837 / 0.7314 / 0.8004 | 3,221 | 0.8934 / 0.8641 / 0.8785 | 2,715 |
| Shellcode | 0.5198 / 0.5730 / 0.5451 | 459 | 0.5292 / 0.5742 / 0.5508 | 458 |
| Worms | 0.6061 / 0.3509 / 0.4444 | 57 | 0.6061 / 0.3922 / 0.4762 | 51 |

Confusion matrices are in `results/final_test_binary_cm.csv`, `results/final_test_multiclass_cm_all.csv`, and `results/final_test_multiclass_cm_unambiguous.csv`.

#### Validation against test

The final models are refit on all of `chrono_train`, which includes the validation rows, so the comparison is indicative rather than controlled.

| Task | Metric | Validation | Test |
|---|---|---:|---:|
| Binary HGB | ROC-AUC | 0.998304 | 0.998076 |
| | PR-AUC | 0.981163 | 0.977028 |
| | F1 | 0.913114 | 0.902352 |
| | Accuracy | 0.986489 | 0.986218 |
| Multiclass RF, `ALL` | Accuracy | 0.967601 | 0.9728 |
| | Macro F1 | 0.569653 | 0.5854 |
| Multiclass RF, `UNAMBIGUOUS` | Accuracy | 0.979964 | 0.9805 |
| | Macro F1 | 0.633742 | 0.6430 |

Binary scores fall slightly from validation to test, and multiclass scores rise slightly. Neither moves by more than 0.016, so the selection did not overfit the validation slice.

#### Artifacts

Artifacts are saved with `joblib` at `compress=3`.

| File | Size |
|---|---:|
| `binary_hgb_model.joblib` | 0.31 MB |
| `multiclass_rf_model.joblib` | 195.80 MB |
| `preprocessor.joblib`, `f0_features.joblib`, `label_map.joblib` | below 0.01 MB each |
| Total | 196.11 MB |

The preprocessor uses `FunctionTransformer(np.float32)` and `FunctionTransformer(np.log1p)` instead of lambdas, so it unpickles outside the notebook. The forest file is too large for a normal GitHub file and is distributed through a GitHub Release. `inference.py` loads the bundle, and `smoke_test.py` runs both predictors on 1,000 rows sampled with seed 42 from `cleaned_deduped.pkl`. That sample includes training rows, so the smoke test checks the code path and not accuracy.

### Rejected Techniques

| Technique | Evidence | Outcome |
|---|---|---|
| `Stime`, `srcip`, `dstip` as features | B6 to B10 and D4 | No gain on the chronological split and lower tree F1 (0.883 and 0.890 against 0.901). Dropped as identifiers. |
| `stcpb`, `dtcpb` | B3 and D4 | No gain (B3 PR-AUC 0.952677 against 0.953429). Left out of `F0`. |
| `F1` port columns | F1 section | Higher validation scores from testbed port identities. Kept as an ablation only. |
| Unpruned or deep trees | D1 and D3 | Training PR-AUC near 1.0 with validation PR-AUC down to 0.802465. |
| Balanced class weights for one tree | D5 | Lower accuracy and macro F1 than unweighted. |
| Unweighted multiclass random forest | RF multiclass | Macro F1 0.511195 against 0.569653 with `balanced_subsample`. |
| Boosting for multiclass | HGB multiclass | Macro F1 0.315292 unweighted. Below the forest on `F0` when balanced, with more false alarms on `Normal`. |
| More than 200 boosting iterations | Staged scores | Validation PR-AUC declines after 100 to 200 iterations. |
| Balanced Logistic Regression for multiclass | M2 | Did not converge in 1,000 iterations. |

### Conclusions and Limitations

Binary detection with HistGradientBoosting reaches ROC-AUC 0.998076 and F1 0.902352 on the held-out later traffic, at 0.73% false alarms on normal flows. Multiclass classification with a balanced random forest reaches 97.28% accuracy but a macro F1 of 0.5854, because the rare classes are hard. A tuned decision tree gets within 0.007 PR-AUC of the best binary model in about 9 seconds, and `ct_state_ttl` alone carries 0.815286 of that tree family's impurity importance.

Per-class weaknesses on `chrono_test`:

| Class | Observation |
|---|---|
| Analysis | F1 0.2252 on `ALL` and 0.0110 on `UNAMBIGUOUS`. 139 of 177 unambiguous rows are predicted `Normal`. |
| DoS | F1 0.3299 on `ALL` and 0.4263 on `UNAMBIGUOUS`. 660 of 1,208 unambiguous rows are predicted `Exploits`. |
| Fuzzers | F1 0.5127 on `ALL` and 0.5437 on `UNAMBIGUOUS`. 2,966 of 5,977 unambiguous rows are predicted `Normal`. |
| Backdoor | F1 0.2662 on `ALL` but 0.7431 on `UNAMBIGUOUS`, so the weakness is mostly label ambiguity. |
| Worms | F1 0.4444 and 0.4762, on only 57 and 51 test rows, so the scores are noisy. |

The evaluation has several limits. It uses one chronological split, with no rolling or expanding windows, and attack prevalence differs across the periods (0.036841 in `chrono_train`, 0.070717 in `chrono_test`). The `UNAMBIGUOUS` scores are higher than the `ALL` scores because ambiguity flags remove rows whose labels conflict, which makes them an upper reference and not a deployment estimate. The `F0` features still depend on UNSW-NB15's synthetic generation: the capture covers three dates in 2015, the row count differs by three from the documentation, `is_ftp_login` holds unexplained values, and rows are out of order inside each raw file. Model comparisons are single-seed. Claims about other networks or operational false-alarm rates would need independent data.