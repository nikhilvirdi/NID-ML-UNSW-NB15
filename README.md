## Network Intrusion Detection ML

This scikit-learn project classifies UNSW-NB15 network flows as normal traffic or attack, and sorts attacks into nine categories. The notebooks trace its development from an audit of a flawed first baseline to a chronological evaluation of decision trees, random forests, and gradient boosting.

It is the successor to my [Network Intrusion Detection MLP (NSL-KDD)](https://github.com/nikhilvirdi/NID-MLP-NSL-KDD), built on a different dataset with a classical approach.

### Stack

| Purpose | Tools |
| --- | --- |
| Modeling and preprocessing | scikit-learn, joblib |
| Data handling | pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Notebook development | Jupyter |

### Dataset

UNSW-NB15 contains 2,540,047 flow records across four CSV files, each described by 49 features. After strict deduplication, 2,027,278 rows remain. Some identical feature vectors carry conflicting attack labels, so multiclass results are also reported on an unambiguous subset that excludes them. [UNSW-NB15 dataset](https://research.unsw.edu.au/projects/unsw-nb15-dataset)

### Problem framing

The binary task labels each flow as normal or attack. The multiclass task predicts one of ten classes: Normal plus Analysis, Backdoor, DoS, Exploits, Fuzzers, Generic, Reconnaissance, Shellcode, and Worms. Rows are split by time, 80/20 with straddling flows purged, so the test set is always later traffic than anything the models were fit on.

### Notebooks

Seven notebooks document the progression to the final models.

- [Flawed baseline](notebooks/01_baseline_flawed.ipynb) is the frozen original, kept as the record of the leakage and duplicate problems the audit found.
- [Clean pipeline](notebooks/02_clean_pipeline.ipynb) covers cleaning, strict deduplication, the chronological split, and the processed data exports.
- [Baselines and ablations](notebooks/03_baselines_and_ablations.ipynb) covers the Dummy and Logistic Regression baselines and the leak-back tests.
- [Decision tree](notebooks/04_decision_tree.ipynb) covers depth, criterion, leaf size, multiclass, and feature importance experiments.
- [Random forest](notebooks/05_random_forest.ipynb) covers the binary and multiclass forests.
- [HistGradientBoosting](notebooks/06_hist_gradient_boosting.ipynb) covers the binary and multiclass boosting runs.
- [Final test](notebooks/07_final_test.ipynb) runs the one-time test evaluation and saves the artifacts.

Notebooks 02 to 07 follow the same pipeline.

1. Drop identifiers and timestamps, deduplicate, and split chronologically. Fit `log1p`, scaling, and one-hot encoding on training rows only.
2. Compare models on a validation slice taken from the end of the training period.
3. Choose one model per task on validation, then evaluate it once on the held-out test period.

### Final test results

The table reports the one-time evaluation on the chronological test set, using the `F0` feature set. Binary ROC-AUC is 0.9981 and PR-AUC is 0.9770. The unambiguous subset excludes test rows whose feature vector appears with conflicting labels.

| Task | Model | Eval set | Accuracy | F1 / Macro F1 |
| --- | --- | --- | --- | --- |
| Binary | HistGradientBoosting | All 405,459 rows | 98.6218% | 0.9024 |
| Multiclass | Random Forest | All 405,459 rows | 97.28% | 0.5854 |
| Multiclass | Random Forest | Unambiguous 401,611 rows | 98.05% | 0.6430 |

Analysis, DoS, Fuzzers, and Worms are the weakest categories. Per-class scores are in `results/final_test_per_class.csv`. A variant that adds destination-port columns scored higher on validation but was rejected as testbed leakage.

Full experimental history, rejected techniques, and evaluation methodology are in [RESEARCH.md](RESEARCH.md).

### Running it

Install the dependencies and place the four raw UNSW-NB15 CSVs and `NUSW-NB15_features.csv` in `data/raw/`. Then run notebooks 02 to 07 in order from a Jupyter-compatible editor. Notebook 01 is the frozen original and should not be re-run. [Dataset files](https://research.unsw.edu.au/projects/unsw-nb15-dataset)

```console
python -m pip install -r requirements.txt
```

The published inference bundle is in `artifacts/`.

- `binary_hgb_model.joblib` contains the binary classifier.
- `multiclass_rf_model.joblib` contains the multiclass classifier. At about 196 MB it is not stored in this repository. Download it from the [GitHub Release](<RELEASE_URL>) into `artifacts/`.
- `preprocessor.joblib` supplies the fitted feature transform.
- `f0_features.joblib` records the input columns and their order.
- `label_map.joblib` maps output indices to class names.

With a DataFrame named `raw_df` containing the cleaned `F0` columns, load the trusted published bundle and predict labels.

```python
from inference import load_artifacts, predict_binary, predict_attack_cat

artifacts = load_artifacts("artifacts")
binary_preds = predict_binary(raw_df, artifacts=artifacts)
attack_preds = predict_attack_cat(raw_df, artifacts=artifacts)
```

Run `python smoke_test.py` to check the bundle on a sample of rows.