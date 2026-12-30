# Student Performance Prediction — Attendance and Engagement

A data-driven decision-making project exploring how student attendance and engagement relate to academic performance. The analysis compares an **ordinal logistic regression** model with a **random forest classifier** to predict ordered performance categories and identify students who may benefit from additional support.

Completed for DAAN 881 — Data Driven Decision Making, Penn State Great Valley, Spring 2026.

## Results at a glance

| Metric | Ordinal Logistic Regression | Random Forest |
|---|---:|---:|
| Test accuracy | 69.79% (67/96) | **70.83% (68/96)** |
| Macro F1-score | 0.71 | **0.72** |
| Low-performance precision | **0.81** | 0.79 |
| Low-performance recall | 84% (21/25) | **92% (23/25)** |
| Low-performance F1-score | 0.82 | **0.85** |

The random forest correctly identified 23 of the 25 low-performing students in the held-out test set. That corresponds to 92% recall, making its performance on the low category particularly relevant to the study's early-support objective. The ordinal model had slightly higher precision for this category and stronger recall for the high-performance category.

Both models were evaluated on the same 96 observations. These results are from the saved notebook outputs, not external validation. See [results.csv](results.csv) for the summarized metrics.

## Research questions

- **Descriptive:** How do attendance and engagement patterns vary across low, medium, and high academic performance groups?
- **Predictive:** Can attendance and engagement predict a student's performance category?
- **Prescriptive:** How might model outputs inform the prioritization of additional student support?

## Dataset

The project uses the public [xAPI-Edu-Data (Students' Academic Performance) dataset](https://www.kaggle.com/datasets/aljarah/xapi-edu-data), collected from the Kalboard 360 learning management system.

- 480 original observations, 16 predictors and one target column.
- No missing values; two exact duplicate rows removed, leaving 478 observations.
- Target: academic performance (`Class`), ordered as Low (L), Medium (M), and High (H).
- Although the dataset contains demographic and academic background variables, the predictive models use only attendance and engagement features.

| Modeling feature | Description |
|---|---|
| `StudentAbsenceDays` | Binary attendance category: Under-7 / Above-7 |
| `RaisedHands` | Classroom participation measure |
| `VisitedResources` | Learning-resource usage measure |
| `AnnouncementsView` | Announcement-viewing activity |
| `Discussion` | Discussion participation measure |

![Academic performance class distribution](figures/class_distribution.png)

## Methodology

### 1. Exploratory data analysis and cleaning

- Examined distributions, group means, categorical counts and engagement-variable correlations.
- Compared the academic performance distributions of different attendance groups.
- Checked for missing values and outliers, removed duplicate observations, and standardized column names and categorical labels.

![Academic performance by attendance category](figures/attendance_vs_performance.png)

### 2. Data preparation

- Retained four engagement features and the binary absence category.
- Encoded attendance as 0 (Under-7) or 1 (Above-7) and the ordinal target as 0 (Low), 1 (Medium), 2 (High).
- Used a stratified 80/20 train/test split with random state 42: 382 training observations and 96 test observations.
- Standardized the engagement features for ordinal logistic regression using a scaler fitted exclusively on the training data. Random forest used the original feature scales.

### 3. Predictive modeling

| Model | Configuration | Purpose |
|---|---|---|
| Ordinal Logistic Regression | `mord.LogisticIT(alpha=1.0)` | Preserve the ordered target and interpret feature coefficients |
| Random Forest | 300 estimators, balanced class weights, random state 42 | Capture nonlinear relationships and compare predictive performance |

### 4. Model evaluation

| Ordinal Logistic Regression | Random Forest |
|---|---|
| ![Ordinal logistic regression confusion matrix](figures/olr_confusion_matrix.png) | ![Random forest confusion matrix](figures/rf_confusion_matrix.png) |

Both models showed their highest class-specific recall for the Low category. The random forest performed better on Low and Medium recall, while ordinal logistic regression performed better on High recall.

![Model accuracy comparison](figures/model_accuracy_comparison.png)

### 5. Interpretation and decision support

| Ordinal model coefficients | Random forest feature importance |
|---|---|
| ![Ordinal logistic regression coefficients](figures/olr_coefficients.png) | ![Random forest feature importance](figures/rf_feature_importance.png) |

Attendance and engagement were associated with performance outcomes. The ordinal model's absence coefficient was negative, while resource usage and raised-hand activity had positive coefficients. The forest's impurity-based importance highlighted resource usage and raised-hand activity.

The notebook also explores the relationship between the mean of the four engagement measures and the random forest's estimated probability of low performance.

![Engagement versus estimated low-performance risk](figures/engagement_vs_risk.png)

The analysis illustrates how predictions could be used to inform supportive outreach, rather than make automatic decisions about students. The relationships are observational, not causal, and the probability estimates have not been calibrated.

## Technology

Python, Pandas, NumPy, Scikit-learn, Mord, SciPy, Matplotlib, Seaborn and Google Colab.

## How to run

1. Download the dataset from the Kaggle link above.
2. Open the existing DAAN881 project notebook in Google Colab.
3. Upload `xAPI-Edu-Data.csv` to the Colab runtime (or update the input path in the notebook).
4. If running outside Colab, install the dependencies with `pip install -r requirements.txt`, adjust the dataset path, and open the notebook in Jupyter.
5. Execute the cells in order. The notebook generates `cleaned_data.csv` during preprocessing.

The original notebook includes its saved results and visualizations; retraining is not required to inspect the project. Exact original dependency versions were not recorded.

## Limitations and future work

- The dataset is small and drawn from one learning management system, limiting generalizability.
- Attendance is represented by only two categories.
- A single 80/20 split provides an initial comparison; repeated or nested validation is needed for more reliable performance estimates and hyperparameter selection.
- The reported probabilities are not calibrated, and observational feature associations cannot establish cause and effect.
- Fairness, subgroup performance, prospective validation, and the privacy implications of educational data would need to be studied before implementing a real early-warning system.

## Repository contents

- Original DAAN881 project notebook — full exploratory analysis, cleaning, modeling and evaluation.
- `figures/` — eight selected visualizations extracted directly from the original notebook.
- `results.csv` — summary of the saved model evaluation results.
- `requirements.txt` — libraries used in the notebook.

## Author

Bilal Khan — DAAN 881, Penn State Great Valley.
