# Predicting Bank Marketing Campaign Success Using Classification and PCA

**Course:** ENG345 - Machine Learning for Engineers  
**Author:** Bulut Buğra Gökdal (220106006165)

## 1. Project Overview
This project predicts whether a bank customer will subscribe to a term deposit (`yes = 1`, `no = 0`) following a marketing phone call. Two classical machine learning models—**Logistic Regression** and **Decision Tree**—are evaluated both **without PCA** and **with PCA** applied to standardized numerical features, and compared against a majority-class baseline (**Always No**).

Because the dataset is heavily imbalanced, **positive-class F1-score** is used as the primary evaluation metric, supported by Precision, Recall, ROC-AUC, and Confusion Matrices.

---

## 2. Dataset & Exploratory Data Analysis
- **Source:** [UCI Bank Marketing Dataset](https://doi.org/10.24432/C5K306) (`bank-additional-full.csv`, Moro, Rita, & Cortez, 2014)
- **Records:** 41,188 rows (May 2008 – November 2010), 20 input features, 1 target (`y`)
- **Class Distribution:** 36,548 `no` (**88.73%**) | 4,640 `yes` (**11.27%**)
- **Data Quality:**
  - 0 blank/missing values
  - 12 exact duplicate rows (removed → **41,176** records)
  - 39,673 records with `pdays = 999` (not previously contacted)
  - Explicit `unknown` category in 6 categorical columns (`default`: 8,597, `education`: 1,731, `housing`: 990, `loan`: 990, `job`: 330, `marital`: 80)

---

## 3. Preprocessing, Feature Engineering & PCA
1. **Duplicate Removal:** Dropped 12 duplicate rows (41,176 records remaining).
2. **Leakage Prevention:** Dropped `duration` (call length), since it is only known after the call ends.
3. **Feature Engineering:** Created binary feature `previously_contacted` (`pdays != 999`) and recoded `pdays = 999` to `-1`. Total input features: **10 numerical + 10 categorical**.
4. **Train-Test Split:** Stratified 80/20 split → **32,940** training records / **8,236** test records (preserving the 11.27% positive rate).
5. **Encoding & Scaling:** One-hot encoding for categorical features (`unknown` retained as a separate category) and `StandardScaler` for numerical features, both fitted inside cross-validation pipelines.
6. **PCA:** Strong correlations exist among macroeconomic indicators (`emp.var.rate`, `euribor3m`, `nr.employed`, up to `0.97`). PCA applied to the 10 standardized numerical features retained **7 components**, explaining **98.43%** of the variance (exceeding the 95% threshold).

---

## 4. Model Training & Hyperparameter Tuning
Models were tuned using **5-fold Stratified Cross-Validation** (`StratifiedKFold`, `shuffle=True`, `random_state=42`) and `GridSearchCV` optimizing for positive-class **F1-score**:
- **Logistic Regression:** `C ∈ {0.01, 0.1, 1, 10}`, `class_weight ∈ {None, balanced}`
- **Decision Tree:** `max_depth ∈ {3, 5, 7, 10}`, `class_weight ∈ {None, balanced}`

### Cross-Validation Results
| Model | Best Parameters | CV F1 | CV Precision | CV Recall | CV ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Baseline (Always No)** | — | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| **Logistic Regression (No PCA)** | `C=10, class_weight=balanced` | 0.4506 | 0.3531 | 0.6225 | **0.7905** |
| **Logistic Regression (PCA 95%)** | `C=1, class_weight=balanced` | 0.4422 | 0.3426 | **0.6238** | 0.7893 |
| **Decision Tree (No PCA)** | `max_depth=5, class_weight=balanced` | **0.4624** | **0.3784** | 0.5950 | 0.7765 |
| **Decision Tree (PCA 95%)** | `max_depth=7, class_weight=balanced` | 0.4507 | 0.3655 | 0.5928 | 0.7711 |

---

## 5. Final Test Set Evaluation (8,236 Records)
| Model | Test F1 | Test Precision | Test Recall | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline (Always No)** | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| **Logistic Regression (No PCA)** | 0.4618 | 0.3595 | **0.6455** | **0.8001** |
| **Logistic Regression (PCA 95%)** | 0.4532 | 0.3495 | 0.6444 | 0.7992 |
| **Decision Tree (No PCA)** | 0.4825 | 0.3908 | 0.6304 | 0.7902 |
| **Decision Tree (PCA 95%)** | **0.4960** | **0.4211** | 0.6034 | 0.7828 |

### Key Takeaways
- **Best Ranking & Recall:** **Logistic Regression (No PCA)** achieved the highest ROC-AUC (**0.8001**) and Recall (**0.6455** — 599 TP, 329 FN, 1,067 FP, 6,241 TN).
- **Best F1 & Precision:** **Decision Tree (PCA 95%)** achieved the highest F1-score (**0.4960**) and Precision (**0.4211**), reducing false positives to **770** (560 TP, 368 FN, 770 FP, 6,538 TN).
- Using `class_weight='balanced'` substantially improved Recall and F1 over the untuned baseline models from the progress report (LR F1: `0.342 → 0.4506`, DT F1: `0.358 → 0.4624`).

---

## 6. Repository Structure
- `bank-additional-full.csv` — Original UCI Bank Marketing dataset
- `progress_report.py` — Data exploration, preprocessing, class distribution plot, and initial 5-fold CV baseline models
- `final_report.py` — Correlation heatmap and PCA explained variance analysis
- `project_code.py` — Interactive terminal demo asking 5 simple customer inputs and returning live predictions from both best models
- `Project_Report.pdf` — Final project report
- `Project_Progress_Report.pdf` — Week 11 progress report
- `class_distribution.png`, `correlation_heatmap.jpg`, `logistic_confusion_matrix.png` — Generated figures

---

## 7. How to Run
```bash
# Install dependencies
pip install pandas numpy matplotlib scikit-learn

# Run the live interactive prediction demo
python project_code.py

8. Limitations
The dataset is chronologically ordered (May 2008 – November 2010), so a chronological split would be more realistic than a random stratified split.

Data comes from a single Portuguese bank during a period of economic change and may not generalize to other institutions or current customer behavior.

High class imbalance and numerous unknown values (especially in default) remain notable challenges.

References
Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306

Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. Decision Support Systems, 62, 22–31. https://doi.org/10.1016/j.dss.2014.03.001
