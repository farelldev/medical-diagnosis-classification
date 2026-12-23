# Medical Diagnosis Classification

A multiclass machine learning project developed for the **GDGoC (Google Developer Groups on Campus) UGM Academic Hacker 2026** case. The objective is to predict one of four respiratory-related diagnosis classes from structured patient, medical-history, and triage data.

> **Dataset availability:** The competition dataset is not included in this repository. It must be obtained through the competition's authorized channel. The notebook and its outputs document the workflow, but reproducing the experiments requires access to the original dataset.

## Project Overview

- **Task:** Multiclass classification
- **Training samples:** 3,600
- **Test samples:** 1,400
- **Input:** Structured data distributed across 16 CSV tables
- **Target classes:** `acute_bronchitis`, `strep_pharyngitis`, `viral_pharyngitis`, `viral_sinusitis`
- **Evaluation metric:** Macro F1-score

The project combines patient information, prior medical-history records, presenting complaints, triage symptoms, symptom severity, and vital signs into an encounter-level feature table.

## Repository Structure

```text
medical-diagnosis-classification/
├── README.md
├── requirements.txt
├── notebooks/
│   └── medical_diagnosis_classification.ipynb
└── images/
    ├── target_distribution.png
    ├── model_comparison.png
    └── confusion_matrix.png
```

## Workflow

1. **Data loading** – Load the competition CSV files from the provided dataset archive.
2. **Exploratory data analysis** – Inspect table structures, class distribution, missing values, duplicates, relationships, timestamps, and feature patterns.
3. **Preprocessing and feature engineering**
   - Normalize coded values and text labels.
   - Group synonymous triage symptoms into eight symptom categories.
   - Convert vital-sign units (including kPa to mmHg and fractional SpO2 to percentages).
   - Correct suspected scale-entry errors and mark implausible values as missing.
   - Aggregate patient and medical-history information at the encounter level.
   - Keep learned median imputation inside model pipelines to avoid fitting imputation statistics on validation folds.
4. **Model development** – Compare a majority-class baseline, Logistic Regression, Random Forest, LightGBM, and XGBoost.
5. **Ensembling** – Build a soft-voting ensemble from XGBoost, LightGBM, and Logistic Regression.
6. **Evaluation and submission** – Evaluate the final candidates using repeated cross-validation and a held-out validation split, then generate test predictions in the required submission format.

## Exploratory Findings

The target distribution is imbalanced, with `strep_pharyngitis` representing only 5.42% of the training set.

![Training target distribution](images/target_distribution.png)

Feature exploration suggested that triage information (presenting complaints, symptoms, and severity) carries much of the predictive signal. Age also contributes, particularly to distinguishing `strep_pharyngitis`. Detailed medical-history features and numeric observations did not provide a meaningful improvement in the feature-group experiments.

## Model Results

### Initial model comparison

The following Macro F1-scores were obtained using 5-fold cross-validation on the development subset:

| Model | Macro F1 |
|---|---:|
| XGBoost | 0.6966 |
| LightGBM | 0.6912 |
| Logistic Regression | 0.6819 |
| Random Forest | 0.6573 |

![Model comparison](images/model_comparison.png)

### Final candidate comparison

Repeated cross-validation on the full training set produced nearly identical results for XGBoost and the soft-voting ensemble:

| Model | Repeated CV Macro F1 | CV standard deviation | 20% validation Macro F1 |
|---|---:|---:|---:|
| XGBoost | **0.7147** | 0.0200 | 0.7338 |
| LightGBM | 0.7076 | 0.0146 | Not evaluated as a final candidate |
| Soft-voting Ensemble | 0.7146 | 0.0157 | **0.7551** |

The ensemble combines predicted probabilities from **XGBoost, LightGBM, and Logistic Regression** using equal-weight soft voting.

The higher ensemble score on the held-out validation split should be interpreted cautiously. The repeated cross-validation results are almost identical, and the validation split contains only 39 `strep_pharyngitis` examples. The available results do not establish that the ensemble is consistently better than XGBoost.

### Per-class evaluation

Both final candidates perform well on `viral_sinusitis` and `acute_bronchitis`, but have more difficulty distinguishing `strep_pharyngitis` from `viral_pharyngitis`.

![Confusion matrices](images/confusion_matrix.png)

| Class | XGBoost F1 | Ensemble F1 |
|---|---:|---:|
| `acute_bronchitis` | 0.873 | 0.889 |
| `strep_pharyngitis` | 0.421 | 0.462 |
| `viral_pharyngitis` | 0.712 | 0.735 |
| `viral_sinusitis` | 0.929 | 0.935 |
| **Macro F1** | **0.734** | **0.755** |

These per-class scores are from the held-out 20% validation split, not the competition leaderboard.

## Running the Notebook

The notebook was developed in Google Colab. To run it:

1. Clone or download this repository.
2. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Obtain the competition dataset through its authorized channel.
4. Upload the dataset ZIP archive to `/content` in Google Colab using the expected filename:

   ```text
   gdgoc-ugm-academic-hacker-2026.zip
   ```

5. Run `notebooks/medical_diagnosis_classification.ipynb` from top to bottom.

The notebook extracts the archive into `/content/dataset`. If your archive or folder structure is different, update `ZIP_PATH`, `DATA_DIR`, `PATH_TRIASE`, and `PATH_RIWAYAT` in the dataset configuration cell.

## Dependencies

The notebook uses:

- NumPy
- pandas
- Matplotlib
- Seaborn
- scikit-learn
- XGBoost
- LightGBM

See [`requirements.txt`](requirements.txt) for the package list. Versions are not pinned, so exact reproducibility across environments is not guaranteed.

## Limitations

- The competition dataset is not distributed with this repository.
- Model performance depends on the competition dataset and the validation strategy.
- `strep_pharyngitis` remains the most challenging class because it is frequently confused with `viral_pharyngitis`.
- This is an academic competition project, not a clinically validated diagnostic system. It must not be used to make real medical decisions.

## Acknowledgment

Developed as part of the **GDGoC UGM Academic Hacker 2026** case.
