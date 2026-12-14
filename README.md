# Predicting Heart Disease Risk from Health Survey Indicators

---

### 👥 **Team Members**

| Name             | GitHub Handle | Contribution                                                             |
|------------------|---------------|--------------------------------------------------------------------------|
| Sumehra Choudhury| @sumehra448   | Feature engineering, XG Boost model training|
| Divya Siddi      | @divyasiddi128-sketch| Data preprocessing, feature engineering, LightGBM model training  |
| Kuldeep Sharma   | @pmehta       | Model selection, hyperparameter tuning, Logic Regression model training  |
| Shithila Urshi   | @ushithila    | Model evaluation, performance analysis, KNN model training               |

---

## 🎯 **Project Highlights**



- Developed machine learning models (Logistic Regression, KNN, XGBoost, and LightGBM) to predict whether an individual has a history of coronary heart disease or heart attack from lifestyle, demographic, and self-reported clinical risk factors in health survey data.
- Our XGBoost model achieved a test PR-AUC of 0.41 (about 7x the 0.055 random baseline) and ROC-AUC of 0.89. At a threshold chosen to reach 80% recall, it identified 2,154 of 2,687 heart attack cases in the held-out test set, with a precision of 0.20. XGBoost was our highest performing model.
- Handled a severely imbalanced outcome (about 5.5% positive) with class weighting, stratified splits and cross-validation, and threshold selection, evaluating on PR-AUC, ROC-AUC, recall, and precision rather than accuracy.
- Prevented data leakage by splitting before preprocessing and fitting all encoders, scalers, and thresholds on training data only.
---

## 👩🏽‍💻 **Setup and Installation**

**Provide step-by-step instructions so someone else can run your code and reproduce your results. Depending on your setup, include:**

### 1. Clone the repository

```bash
git clone <(https://github.com/Break-Through-Tech/Healthcare-2B-predicting-heart-disease-risk-from-health-survey-indicators.git)>
cd Healthcare-2B-predicting-heart-disease-risk-from-health-survey-indicators
```

### 2. Create and activate a virtual environment

Python 3.11 or newer is recommended.

**Windows:**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**Mac/Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy joblib ipykernel xgboost lightgbm
```

### 4. Dataset

The dataset files are in the `data/` folder:

- `heart_2022_with_nans.csv` and `heart_2022_no_nans.csv`: raw survey data
- `X_train_processed.csv.gz`, `X_test_processed.csv.gz`, `y_train.csv`, `y_test.csv`: cleaned, encoded, and scaled train/test splits (80/20, stratified, `random_state=42`) used by all model notebooks


---

## 🏗️ **Project Overview**

This project was completed as part of the **Break Through Tech AI Program**, through the AI Studio, where our team worked on a real-world machine learning challenge from an industry host. Over the course of the Studio, we took the project from raw data to trained, evaluated models, applying the full ML workflow: exploratory data analysis, feature engineering, model training and tuning, and evaluation.

**Objective:** Our AI Studio host was **Accenture**, and our challenge was to build a machine learning model that predicts whether an individual has a history of coronary heart disease or heart attack, using lifestyle, demographic, and self-reported clinical risk factors from health survey data.

**Scope:** We worked with the 2022 health survey dataset of about 246,000 respondents and roughly 40 survey questions covering demographics, health conditions, lifestyle habits, and functional limitations. Only about 5.5% of respondents reported a heart attack, so the project centered on handling a heavily imbalanced outcome. Our work covered:

- Cleaning the data and engineering features (encoding, log transforms, scaling) without data leakage
- Training and comparing four models: Logistic Regression, KNN, XGBoost, and LightGBM
- Evaluating with metrics suited to imbalanced data (PR-AUC, ROC-AUC, recall, and precision) instead of accuracy
- Investigating which features drive predictions, including testing whether one feature (`HadAngina`) overlaps too closely with the outcome

**Real-world significance:** Heart disease is one of the leading causes of death in the United States, and many cases are linked to risk factors that can be identified and changed early. A model that flags higher-risk individuals from information people can report themselves, without lab tests or imaging, could help prioritize who gets screened or followed up, and shows which factors matter most for prevention. Because the model is trained on survey data, it's a screening and insight tool, not a diagnostic one: at our chosen threshold it catches about 80% of cases while producing many false alarms, which is acceptable for low-cost follow-up but not for clinical decisions on its own.

## 📊 **Data Exploration**

### Dataset

- **Origin:** 2022 health survey data on adults in the United States [confirm the source, e.g., CDC BRFSS, and add a link].
- **Format and size:** CSV files in `data/`. We used the cleaned version with no missing values (`heart_2022_no_nans.csv`), which has about **246,000 respondents** and **40 columns**.
- **Type of data:** Mostly categorical, self-reported survey answers (Yes/No health conditions, ordered scales like general health and age group, and unordered categories like state and race/ethnicity), plus six numeric columns: BMI, height, weight, sleep hours, and days of poor physical and mental health.
- **Target:** `HadHeartAttack` (Yes/No). Only **about 5.5%** of respondents answered Yes, so the outcome is heavily imbalanced.

### Exploration and preprocessing

1. **Missing values:** We checked missingness per column and dropped rows with a missing outcome, since the target can't be imputed. The final dataset has no missing values.
2. **Train/test split first:** We made an 80/20 stratified split (`random_state=42`) before any fitting, so train and test keep the same ~5.46% positive rate.
3. **Encoding:** Yes/No columns became 0/1. Ordered categories (general health, age group, smoking status, last checkup, e-cigarette use, and others) were mapped to ordered integers. Unordered categories (state, race/ethnicity, tetanus shot type) were one-hot encoded.
4. **Feature reduction:** We dropped height and weight and kept BMI, since BMI is calculated from them.
5. **Transforms:** We applied a log transform (`log1p`) to BMI and to the days-of-poor-health columns, then standardized the numeric columns. All encoders and scalers were fit on the training set only to prevent leakage.
6. **Final shape:** 196,817 training rows and 49,205 test rows, each with 86 numeric features.

### Insights from EDA

- **Severe class imbalance (~5.5% positive).** This shaped our whole approach: class weighting, stratified splits and cross-validation, a tuned decision threshold, and PR-AUC and recall instead of accuracy.
- **Right-skewed numeric features.** Most people report 0 unhealthy days, with a second spike at 30. The IQR method flagged about 16% of rows as outliers in physical health days and 13% in mental health days, but these are real responses, not errors, so we kept them and used a log transform instead of removing rows.
- **Weak individual associations.** Cramér's V values between categorical features and the outcome were generally low to moderate, consistent with heart disease risk depending on many factors combined, not any single answer. This is why we relied on models that combine many features.
- **One dominant feature.** `HadAngina` accounts for most of the XGBoost model's performance (cross-validated PR-AUC falls from 0.42 to 0.26 without it). It overlaps conceptually with the outcome, so we report results with and without it.
- **State** has many categories and some are rare (under 1% of rows). We kept it per our advisor's feedback and one-hot encoded it.

### Challenges and assumptions

- **Self-reported, cross-sectional data.** Answers depend on respondents' recall, and the survey can't show whether a condition came before or after a heart attack, so results show association, not causation.
- **Possible target overlap.** Features like angina and chest scans may partly reflect the outcome. We tested this with an ablation instead of assuming either way.
- **Which rows to keep.** The raw file with missing values keeps more rows but needs imputation, while the no-missing-values version is smaller [confirm which one your final models use and note any trade-off].
- **Technical gotcha.** Newer pandas stores text columns as `str`, not `object`, so our first check for categorical columns missed eight of them. We caught this when XGBoost raised an error and fixed it in the shared preprocessing notebook.
- **Assumptions:** outliers are valid responses, ordered categories are treated as evenly spaced integers, and the survey sample is representative enough for screening-level conclusions.

### Visualizations

<img width="972" height="695" alt="Screenshot 2026-12-13 225021" src="https://github.com/user-attachments/assets/cf0b23e4-1738-4de9-8440-275358c2d38a" />
<img width="962" height="691" alt="Screenshot 2026-12-13 224749" src="https://github.com/user-attachments/assets/e650d3b7-a34e-4f30-8b6f-9d2fe90bc470" />
<img width="961" height="710" alt="Screenshot 2026-12-13 224223" src="https://github.com/user-attachments/assets/2a579173-298f-4c1e-bf89-861f2b975d6c" />






## 🧠 **Model Development**

### Models used

We trained and compared four classifiers on the same preprocessed data:


| **Logistic Regression** | Interpretable linear baseline |
| **KNN** | Distance-based comparison |
| **XGBoost** | Gradient-boosted trees, our strongest candidate |
| **LightGBM** | Fast gradient-boosted trees, similar in spirit to XGBoost |


### Training setup

- **Split:** 80% train / 20% test (196,817 / 49,205 rows), stratified on the outcome, `random_state=42`. Both sets keep about 5.46% positive cases.
- **Cross-validation:** 5-fold stratified cross-validation on the training set only. The test set was held out until final evaluation.
- **Imbalance handling:** class weighting (`scale_pos_weight` of about 17 for XGBoost, `class_weight="balanced"` for the others). We chose not to resample with SMOTE, because most features are categorical and the data is large.
- **Metrics:** PR-AUC (our primary metric), ROC-AUC, recall, precision, and F1. We did not use accuracy, since predicting "no heart attack" for everyone would score about 94.5%.
- **Baseline:** a random classifier has a PR-AUC equal to the positive rate, about 0.055.
- **Decision threshold:** chosen from out-of-fold training predictions to reach 80% recall, then applied unchanged to the test set.

### Feature selection

- **Dropped before modeling:** height and weight (redundant with BMI).
- **Kept after advisor feedback:** `State`, one-hot encoded.
- **Transformations:** a log transform on skewed numeric columns (BMI, days of poor physical and mental health), then standardization.

### Hyperparameter tuning (XGBoost)

- **Method:** randomized search, 20 combinations, 5-fold stratified cross-validation, scored on PR-AUC.
- **Search space:** `max_depth`, `learning_rate`, `n_estimators`, `subsample`, `colsample_bytree`, `min_child_weight`.
- **Best settings:** `max_depth=4`, `learning_rate=0.05`, `n_estimators=200`, `min_child_weight=5`, `subsample=1.0`, `colsample_bytree=1.0`.
- **Effect:** cross-validated PR-AUC rose only from 0.413 to 0.422, within fold-to-fold noise. The defaults were already reasonable and the model wasn't overfitting (train and test scores were close).

### XGBoost results

| Metric | Cross-validation (tuned) | Test set |
|---|---|---|
| PR-AUC | 0.4216 | 0.4133 |
| ROC-AUC | 0.8914 | 0.8889 |
| Recall | n/a | 0.80 |
| Precision | n/a | 0.20 |

Test confusion matrix at the chosen threshold: 2,154 true positives, 533 false negatives, 8,823 false positives, 37,695 true negatives. About four false alarms per heart attack caught.


### Key takeaways

- Test performance matched cross-validation, so the model generalizes.
- Predicted probabilities are inflated by class weighting (the calibration curve sits below the diagonal), so rankings and the threshold are valid but outputs shouldn't be read as absolute risk.
- Further gains are more likely to come from feature changes, threshold choice, or blending models than from more tuning.


---

## 📈 **Results & Key Findings**

### Model comparison (held-out test set)

Thresholds for XGBoost, LightGBM and KNN were chosen from out-of-fold training predictions to reach about 80% recall, then applied unchanged to the test set.

| Metric | Logistic Regression | **XGBoost** | LightGBM | KNN |
|---|---|---|---|---|
| PR-AUC | 0.404 | **0.413** | 0.409 | 0.326 |
| ROC-AUC | 0.886 | **0.889** | 0.886 | 0.825 |
| Recall | 0.521* | 0.802 | 0.800 | 0.800 |
| Precision | 0.422* | 0.196 | 0.195 | 0.133 |
| F1 | 0.466* | 0.315 | 0.314 | 0.228 |

\*Logistic regression was evaluated at a different operating point (recall about 0.52 instead of 0.80), so its precision and F1 can't be compared directly with the other columns. PR-AUC and ROC-AUC don't depend on the threshold, so they are the fair comparison. The random-guess baseline for PR-AUC is about 0.055.

**XGBoost vs. LightGBM at about 80% recall:**

| | XGBoost | LightGBM |
|---|---|---|
| Recall | 80% | 80% |
| True positives | 2,154 / 2,687 | 2,146 / 2,687 |
| Precision | 20% | 19.54% |

**XGBoost confusion matrix (test set, 49,205 rows):**

| | Predicted No | Predicted Yes |
|---|---|---|
| **Actual No** | 37,695 | 8,823 |
| **Actual Yes** | 533 | 2,154 |

### How the models performed

- **XGBoost, LightGBM and logistic regression are essentially tied.** Their PR-AUC values (0.404 to 0.413) and ROC-AUC values (0.886 to 0.889) differ by less than the fold-to-fold variation we saw in cross-validation (about 0.012 PR-AUC), so we can't claim a clear winner. XGBoost ranked first on both metrics by a small margin.
- **A simple model is competitive.** Logistic regression nearly matches the boosted models and is easy to interpret, which makes it a good choice when explaining which factors drive risk matters.
- **KNN is clearly weakest** (PR-AUC 0.326, ROC-AUC 0.825). A likely reason is that distance-based methods struggle with 86 mostly binary and one-hot features, where distances carry little information.
- **Precision is low at 80% recall for every model.** XGBoost and LightGBM produce about four false alarms per heart attack caught, and KNN about six and a half. The precision-recall curve shows how to trade recall for precision: for XGBoost, precision is about 0.5 at 50% recall.
- **The models generalize.** For XGBoost, test PR-AUC (0.413) closely matches cross-validated PR-AUC (0.422), and train and validation scores were close.
- **Probabilities are inflated by class weighting** (see the calibration curve), so scores are for ranking and thresholding, not absolute risk.

### Key findings

2. **Other strong predictors** include difficulty walking, age category, general health, prior stroke, and diabetes, all clinically plausible. [Update from your final feature importance plot.]
3. **No single feature separates the classes.** Associations between individual features and the outcome were low to moderate, so the models rely on combining many weak signals.
4. **Hyperparameter tuning added little** (XGBoost cross-validated PR-AUC rose from 0.413 to 0.422). Future gains are more likely to come from feature changes, threshold choice, or blending models.
5. **Recommendation:** use XGBoost (or LightGBM) when ranking performance matters most, and logistic regression when interpretability matters, since their performance is nearly the same.



**Visualizations:**

* Confusion matrix, precision-recall curve, feature importance plot, prediction distribution, outputs from fairness or explainability tools
<img width="823" height="560" alt="Screenshot 2026-12-04 195835" src="https://github.com/user-attachments/assets/fa3a5927-c7d4-4e88-b619-43a74d59e43b" />
<img width="630" height="567" alt="Screenshot 2026-12-04 195904" src="https://github.com/user-attachments/assets/1b1eb191-6ed6-4d08-8b14-aab04295b575" />
<img width="822" height="482" alt="Screenshot 2026-12-11 111207" src="https://github.com/user-attachments/assets/420676a8-bc01-4b25-a978-41320d6d6c46" />
---

## 🚀 **Next Steps**

**Limitations**
- Low precision (about 20% at 80% recall), so the model would flag many false alarms.
- `HadAngina` accounts for much of the performance and may overlap with the outcome. Without it, PR-AUC drops to about 0.26.
- Self-reported, cross-sectional survey data shows association, not causation, and the models are not validated for clinical use.
- Predicted probabilities are inflated by class weighting, so scores are for ranking, not absolute risk.

**With more time**
- Rerun tuning and the threshold step on a feature set without `HadAngina`, with a wider search (regularization, class weights).
- Add engineered features (comorbidity and disability counts) and test a blended ensemble of the top models.
- Calibrate the probabilities, and evaluate performance across subgroups (sex, age, race/ethnicity) to check fairness.

**Future directions**
- Validate on other survey years or external datasets, ideally with clinical or longitudinal data.
- Try SMOTENC or balanced ensembles to compare against class weighting.

---

## 📝 **License**

This project is licensed under the MIT License.
The MIT License permits others to use, reproduce, modify, and distribute the project's code, provided that the original copyright and license notices are retained.
---

## 🙏 **Acknowledgements** 

We would like to thank **Break Through Tech** for giving us the opportunity to work on a real-world machine learning project through the AI Studio, and for the mentorship, structure, and community that made it possible.

We are especially grateful to our Challenge Advisor, **Joseph Chiasson**, for their guidance and feedback throughout the project. 

Finally, we thank the Centers for Disease Control and Prevention (CDC) for making the Behavioral Risk Factor Surveillance System (BRFSS) data publicly available, and our teammates for their collaboration and hard work.
