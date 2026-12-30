# Spam Prediction

A machine-learning project for classifying messages as **spam** or **not spam** using structured message-related features. The project explores data cleaning, exploratory data analysis, class-imbalance handling, model comparison, hyperparameter tuning, and model explainability.

## Project Overview

The analysis is implemented in the Jupyter notebook:

`notebooks/Spam Prediction.ipynb`

The notebook loads a dataset containing 20,000 records and the following columns:

| Feature | Description |
|---|---|
| `num_links` | Number of links in the message |
| `num_words` | Number of words in the message |
| `has_offer` | Indicator for whether the message contains an offer |
| `sender_score` | Sender-related score |
| `all_caps` | Indicator for whether the message contains all-caps text |
| `is_spam` | Target label: 1 = spam, 0 = not spam |

The dataset is not included in this repository. For retraining, place the original file at `data/spam_detection_dataset.csv`; the notebook resolves this path relative to the repository root or `notebooks/` directory.

## Workflow

1. **Data inspection and cleaning**
   - Inspect dataset dimensions, data types, descriptive statistics, and missing values.
   - Examine feature distributions and potential outliers.
   - Remove duplicate records (402 duplicates in the notebook's recorded run).

2. **Exploratory data analysis**
   - Visualize numerical feature distributions using histograms and boxplots.
   - Examine the target-class distribution and feature cardinality.

3. **Model development**
   - Separate the predictors and target variable.
   - Split the data into training and testing sets using a stratified split (80:20).
   - Use SMOTE within the training pipeline to address class imbalance.
   - Apply feature scaling to Logistic Regression; tree-based models are not scaled.

4. **Model comparison**
   - Logistic Regression
   - Decision Tree
   - Random Forest
   - XGBoost

5. **Evaluation and tuning**
   - Use 5-fold Stratified K-Fold cross-validation.
   - Compare models using ROC-AUC, F1-score, classification reports, and confusion matrices.
   - Tune XGBoost with GridSearchCV using F1-score as the selection metric.

6. **Model explainability**
   - Use SHAP TreeExplainer to inspect global feature importance and an individual prediction.

## Repository Structure

```text
Spam-Prediction/
├── notebooks/
│   ├── Spam Prediction.ipynb
│   ├── Model_Columns.pkl
│   └── XGB_Model.pkl
├── app.py
├── requirements.txt
└── .gitignore
```

- `app.py` provides single-record and batch CSV inference using the saved XGBoost pipeline.


## Installation

Clone the repository:

```bash
git clone https://github.com/anikettiwari670-alt/Spam-Prediction.git
cd Spam-Prediction
```

Create and activate a virtual environment (recommended):

```bash
python -m venv .venv
```

Windows:

```bash
.venv\\Scripts\\activate
```

macOS / Linux:

```bash
source .venv/bin/activate
```

Install the listed dependencies:

```bash
pip install -r requirements.txt
```

SHAP is included in `requirements.txt`; install the project dependencies using `pip install -r requirements.txt`.

## Dataset Setup

The original dataset is not committed. Place it at `data/spam_detection_dataset.csv` in the repository. The notebook resolves this path whether Jupyter is started from the repository root or the `notebooks/` directory.

## Dataset Setup

Place the dataset in a local `data/` directory (or another location of your choice). The notebook currently contains an absolute Windows file path that points to the original development machine.

Update the `pd.read_csv(...)` statement in the notebook to point to your local copy. For example, if the CSV is stored in the repository's `data/` directory:

```python
spam_data = pd.read_csv("../data/spam_detection_dataset.csv")
```

The relative path above assumes the notebook is run from the `notebooks/` directory. Adjust it if your working directory differs.

## Running the Notebook

Start Jupyter:

```bash
jupyter notebook
```

Open `notebooks/Spam Prediction.ipynb` and run the cells in sequence after configuring the dataset path.

## Model Artifact

The notebook saves the tuned XGBoost pipeline and its expected feature-column names using Joblib. The saved pipeline includes the preprocessing/resampling/model steps defined in the notebook. The Streamlit app loads this artifact from `notebooks/XGB_Model.pkl` and aligns incoming records to its saved feature list.

Run the app from the repository root with `streamlit run app.py`.

Only load Joblib or pickle files from sources you trust.

## Limitations

- The dataset is not included in this repository; results cannot be reproduced without obtaining it.
- The notebook uses structured features rather than directly processing raw message text.
- The app accepts structured numeric features; it does not tokenize or classify raw message text.
- The dataset is not included; add the original CSV at `data/spam_detection_dataset.csv` to reproduce training.
- Performance metrics depend on the dataset and execution environment. No fixed accuracy or performance claim is made here.

## Technologies Used

- Python
- NumPy and Pandas
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- Imbalanced-learn (SMOTE)
- SHAP
- Joblib
- Jupyter Notebook

## Author

**Aniket Tiwari**

GitHub: [anikettiwari670-alt](https://github.com/anikettiwari670-alt)
