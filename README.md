# ORBIT — Retail Supply-Demand Forecasting

A machine-learning project for forecasting daily retail unit sales across product–store combinations using historical sales, calendar events, SNAP indicators, and selling-price information from the **M5 Forecasting – Accuracy** dataset.

The project compares a seasonal baseline with gradient-boosted tree models, uses chronological rolling validation, and evaluates a selected XGBoost model on a separate 476-day holdout period.

> **Dataset note:** The original M5 data is hosted on Kaggle and is subject to the competition's terms. The raw dataset and large derived data files are intentionally not stored in this repository. See [Dataset and setup](#dataset-and-setup).

---

## Contents

- [Project overview](#project-overview)
- [Dataset](#dataset)
- [Repository structure](#repository-structure)
- [Methodology](#methodology)
- [Feature engineering](#feature-engineering)
- [Models and validation design](#models-and-validation-design)
- [Results](#results)
- [Interpretation and limitations](#interpretation-and-limitations)
- [Environment](#environment)
- [Dataset and setup](#dataset-and-setup)
- [Running the notebooks](#running-the-notebooks)
- [Reproducibility notes](#reproducibility-notes)
- [References](#references)

---

## Project overview

Retail demand forecasting estimates how many units of a product are likely to be sold at a particular store on a future date. Reliable forecasts can support replenishment, inventory allocation, and operational planning. The task is challenging because retail demand varies across products, stores, weekdays, events, prices, and promotional or assistance-program calendars. Many product–store series also contain long stretches of zero sales.

**ORBIT** formulates the task as a global supervised time-series forecasting problem. A single model learns from multiple product–store series using shared historical, product, store, and calendar information.

### Objectives

1. Audit and explore the historical retail sales data.
2. Build leakage-aware calendar, price, lag, and rolling features.
3. Establish a Seasonal Naive baseline.
4. Compare LightGBM and XGBoost models with chronological rolling validation.
5. Select a candidate model using multiple validation metrics rather than a single score.
6. Retrain the selected model family on pre-test history and evaluate it on a later holdout period.
7. Analyse performance by category, store, department, forecast window, and residual distribution.

## Dataset

The project uses the **M5 Forecasting – Accuracy** dataset, which contains Walmart retail unit sales and supporting calendar and price information.

- **Source:** [Kaggle — M5 Forecasting: Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data)
- **Products:** 3,049 items
- **Stores:** 10
- **States:** 3 (California, Texas, and Wisconsin)
- **Product–store time series:** 30,490
- **Historical sales period used:** 29 January 2011 – 24 April 2016
- **Sales history:** 1,913 daily observations per product–store series
- **Categories:** FOODS, HOBBIES, HOUSEHOLD
- **Departments:** 7

The source data provides three principal types of information:

| Data source | Information used in the project |
|---|---|
| Sales | Daily unit sales and product/store metadata |
| Calendar | Dates, weekday information, events, and state-level SNAP indicators |
| Sell prices | Weekly selling price by item and store |

### Input files expected by the notebooks

The notebooks currently expect these project-prepared files inside `data/raw/`:

```text
data/raw/
├── sales_clean.csv
├── calendar_clean.csv
└── sell_prices_clean.csv
```

These are the project-side input filenames. The Kaggle download uses its original competition filenames (including `sales_train_validation.csv`, `calendar.csv`, and `sell_prices.csv`). Prepare schema-compatible project input files before running the notebooks; do not assume that changing a filename alone is sufficient if the columns or data types differ.

The competition also distributes files such as `sales_train_evaluation.csv` and `sample_submission.csv`. They are not listed as required inputs by the current notebook pipeline.

**The dataset is not redistributed here.** Download it from Kaggle after signing in and reviewing/accepting the applicable competition rules. Do not commit the original CSVs or derived row-level sales data to this repository.

## Repository structure

The repository is organised around the four notebooks and the results folders used by the project:

```text
Orbit-Supply-Demand-Forecasting/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── raw/
│   │   └── README.md          # Dataset download and input-file instructions
│   └── processed/             # Generated locally; not committed
│
├── notebooks/
│   ├── 01_Data_Audit_EDA_Preparation.ipynb
│   ├── 02_Baseline_and_Modeling.ipynb
│   ├── 03_Advanced_Modeling_and_Comparison.ipynb
│   └── 04_Final_Model_and_Test_Evaluation.ipynb
│
├── results/
│   ├── evaluation/
│   ├── four_month_baseline_summary/
│   └── One_Year_Validation/
│
└── reports/
    └── Orbit_Supply_Demand_Forecasting_Report_Final.pdf
```

Some generated folders and files may be absent from a fresh clone because large intermediate datasets, prediction files, and model binaries are excluded. They are created by the notebooks when the pipeline is run.

## Methodology

The workflow is divided into four notebook stages.

### 1. Data audit, EDA, and preparation

`01_Data_Audit_EDA_Preparation.ipynb`

- Checks file availability, schema, missing values, duplicate identifiers, sales values, calendar alignment, and price-key uniqueness.
- Examines sales behaviour across dates, weekdays, categories, and product–store series.
- Reshapes historical sales into product–store–date observations and joins calendar and weekly price information.
- Processes data in batches and stores intermediate outputs in Parquet format to control memory use.
- Builds the initial historical feature dataset.

The original sales data contains substantial zero demand. The EDA found that approximately **68.2% of daily sales observations are zero**, which makes intermittent demand an important modelling challenge.

### 2. Baseline and initial model comparison

`02_Baseline_and_Modeling.ipynb`

- Establishes a Seasonal Naive baseline based on the previous week's sales pattern.
- Trains a global LightGBM model using the engineered feature set.
- Evaluates four consecutive 28-day validation windows from **15 September 2014 to 4 January 2015**.
- Uses recursive daily predictions within each 28-day window.
- Examines overall errors, bias, category-level performance, store-level performance, and feature importance.

### 3. Advanced modelling and one-year validation

`03_Advanced_Modeling_and_Comparison.ipynb`

- Uses a chronological training/validation split.
- Compares Seasonal Naive, LightGBM with L1 objective, LightGBM with L2 objective, and XGBoost.
- Evaluates a full 364-day validation period using 13 consecutive 28-day folds.
- Applies recursive forecasting within each fold and refreshes the history with actual observations at the beginning of the next fold.
- Compares MAE, RMSE, WAPE, and aggregate forecast bias.
- Analyses category-wise and store-wise performance, feature importance, and a rolling category-level bias-calibration experiment.

### 4. Final training and holdout evaluation

`04_Final_Model_and_Test_Evaluation.ipynb`

- Extends the training features through **4 January 2015**.
- Trains a final XGBoost model on all pre-test observations.
- Evaluates the model on **5 January 2015 – 24 April 2016**.
- Uses 17 consecutive 28-day recursive forecast windows.
- Compares the final model with a Seasonal Naive baseline.
- Performs category-wise, store-wise, department-wise, temporal, and residual analysis.

## Feature engineering

The modelling matrix contains **23 input features**: 10 categorical and 13 numerical features. The target variable is `sales` and is not counted among the 23 inputs.

### Categorical features (10)

| Feature | Description |
|---|---|
| `item_id` | Product identifier |
| `dept_id` | Department identifier |
| `cat_id` | Product category |
| `store_id` | Store identifier |
| `state_id` | State identifier |
| `weekday` | Weekday name |
| `event_name_1` | Primary calendar event |
| `event_type_1` | Primary event type |
| `event_name_2` | Secondary calendar event |
| `event_type_2` | Secondary event type |

### Numerical features (13)

| Feature | Description |
|---|---|
| `wday` | Numeric weekday indicator |
| `month` | Calendar month |
| `year` | Calendar year |
| `snap_state` | SNAP indicator selected for the series' state and date |
| `sell_price` | Item/store selling price for the relevant week |
| `lag_1` | Sales one day earlier |
| `lag_7` | Sales seven days earlier |
| `lag_14` | Sales fourteen days earlier |
| `lag_28` | Sales twenty-eight days earlier |
| `rolling_mean_7` | Mean sales over the preceding seven days |
| `rolling_mean_28` | Mean sales over the preceding twenty-eight days |
| `rolling_std_7` | Sample standard deviation over the preceding seven days |
| `rolling_std_28` | Sample standard deviation over the preceding twenty-eight days |

### Leakage prevention

Lag and rolling features are computed separately for each product–store series. Historical sales are shifted by one day before rolling statistics are calculated. Therefore, the feature vector for day *t* uses only information available before day *t*; the current day's target is not included in its own features.

The first 28 days are excluded from the engineered training features because the selected 28-day lag/rolling history is not yet available. Feature calculations are checked against historical values and saved outputs.

### SNAP handling

SNAP indicators vary by state and date. During final-test diagnostics, an initial inference implementation incorrectly reused the first test date's SNAP value across later dates. This was identified and corrected. The final reported test results use a daily SNAP value derived from the current forecast date's calendar row and the relevant state. **Only the corrected dynamic-SNAP results are reported below.**

## Models and validation design

### Models compared during one-year validation

| Model | Objective / approach |
|---|---|
| Seasonal Naive | Repeats the previous week's daily pattern |
| LightGBM L1 | Gradient-boosted trees trained with an L1 regression objective |
| LightGBM L2 | Gradient-boosted trees trained with an L2 regression objective |
| XGBoost | Histogram-based gradient-boosted trees with squared-error objective |

### Chronological split

| Stage | Dates | Length |
|---|---|---:|
| One-year training | 26 Feb 2011 – 5 Jan 2014 | 1,045 days |
| One-year validation | 6 Jan 2014 – 4 Jan 2015 | 364 days |
| Final holdout test | 5 Jan 2015 – 24 Apr 2016 | 476 days |

The first 28 days of the overall history are used to establish lag/rolling history and are not part of the engineered training rows.

### Rolling validation and recursive forecasting

The one-year validation period is divided into **13 folds × 28 days**. Each fold forecasts one day at a time. After each daily prediction, the predicted value is added to the history used to construct the following day's lag and rolling features. At the beginning of the next fold, the history is refreshed with the preceding actual observations.

The final holdout period is evaluated in **17 folds × 28 days**, using the same rolling-window structure. This is not a single uninterrupted 476-day recursive rollout: each new 28-day fold starts from the recent actual history available before that fold.

### Evaluation metrics

- **MAE (Mean Absolute Error):** Average absolute difference between actual and predicted sales. Lower is better.
- **RMSE (Root Mean Squared Error):** Square root of mean squared error; larger errors receive greater weight. Lower is better.
- **WAPE (Weighted Absolute Percentage Error):** Total absolute error divided by total actual sales, expressed as a percentage. Lower is better.
- **Bias:** Difference between total predicted and total actual sales, divided by total actual sales. Positive values indicate over-forecasting; negative values indicate under-forecasting. Values near zero indicate aggregate balance, not necessarily accurate individual predictions.

## Results

### One-year validation: overall model comparison

The following results are pooled across all 13 validation folds (364 days; 11,098,360 product–store–day observations).

| Model | MAE ↓ | RMSE ↓ | WAPE ↓ | Bias |
|---|---:|---:|---:|---:|
| LightGBM L1 | **0.8417** | 2.5067 | **71.58%** | -36.81% |
| XGBoost | 0.9196 | 2.4733 | 78.20% | **-0.23%** |
| LightGBM L2 | 1.0171 | **2.4378** | 86.49% | +13.70% |
| Seasonal Naive | 1.1006 | 3.0467 | 93.59% | +0.13% |

**Interpretation:** LightGBM L1 achieved the lowest MAE and WAPE, but it substantially underpredicted total demand. LightGBM L2 achieved the lowest RMSE but overpredicted aggregate demand. XGBoost did not lead every error metric; it was selected as the best-balanced candidate because it combined competitive errors with near-zero aggregate bias and relatively stable fold-wise bias. The model-selection decision was made from validation evidence, not from final-test results.

### Final holdout test: corrected SNAP implementation

The final test contains 476 days, 17 folds, and 14,513,240 observations.

| Model | MAE ↓ | RMSE ↓ | WAPE ↓ | Bias |
|---|---:|---:|---:|---:|
| Corrected XGBoost | **1.0041** | **2.3793** | **79.18%** | -1.51% |
| Seasonal Naive | 1.1776 | 2.9126 | 92.86% | -1.61% |

Relative to Seasonal Naive, corrected XGBoost reduced MAE by approximately **14.73%**, reduced RMSE by approximately **18.31%**, and reduced WAPE by approximately **13.68 percentage points**.

The final XGBoost model was trained on 42,960,410 observations with 23 features and 300 boosting rounds. The final training configuration was revised relative to the one-year validation XGBoost configuration; therefore, the final model should be understood as the selected XGBoost model family retrained with a revised configuration, not as an identical hyperparameter reproduction of the validation model.

### Category-wise final test results

| Category | XGBoost MAE | Seasonal Naive MAE | XGBoost WAPE | XGBoost Bias |
|---|---:|---:|---:|---:|
| FOODS | 1.3124 | 1.5310 | 74.29% | -0.23% |
| HOBBIES | 0.7293 | 0.8264 | 107.77% | +4.28% |
| HOUSEHOLD | 0.7293 | 0.8819 | 80.76% | -7.31% |

XGBoost improved MAE in all three categories. However, the HOBBIES WAPE remained above 100%, and HOUSEHOLD showed under-forecast bias. Aggregate performance therefore should not be interpreted as uniform accuracy across all categories.

### Store-wise and department-wise findings

- XGBoost achieved lower MAE and RMSE than Seasonal Naive in all ten stores.
- Store-level bias was not uniformly better: some stores that were close to unbiased under Seasonal Naive had larger bias under XGBoost.
- XGBoost achieved lower WAPE than Seasonal Naive in all seven departments.
- HOBBIES_2 and HOUSEHOLD_2 remained challenging, with WAPE above 100%.

### Feature importance

The five highest XGBoost gain-importance features in the one-year validation experiment were:

| Feature | Relative gain importance |
|---|---:|
| `rolling_mean_7` | 44.69% |
| `lag_1` | 19.64% |
| `rolling_mean_28` | 17.02% |
| `lag_7` | 5.99% |
| `item_id` | 3.34% |

This indicates that recent sales history was highly influential for the fitted XGBoost model. Gain-based importance is model-specific and should not be interpreted as evidence of causation.

### Temporal and residual diagnostics

- Across the 17 final-test folds, WAPE ranged from **75.52% to 83.14%**.
- Fold-level bias ranged from approximately **-5.10% to +3.93%**.
- The aggregate actual-versus-predicted series followed broad demand movements, while sharp peaks and sudden changes were harder to match.
- Residual sampling showed both over- and under-forecasting. The sampled frequency of positive residuals was higher, but some negative residuals had larger magnitudes. This is compatible with a slightly negative aggregate bias.

## Interpretation and limitations

The final results show that the corrected XGBoost pipeline outperformed the Seasonal Naive baseline on aggregate MAE, RMSE, and WAPE over the 476-day holdout. It is a meaningful improvement over the baseline, but the remaining WAPE of 79.18% indicates that substantial forecasting error remains.

Key limitations include:

1. **Intermittent demand:** A large proportion of observations are zero, making item-level demand difficult to predict.
2. **Segment variation:** Aggregate metrics hide substantial differences across categories, stores, and departments.
3. **Recursive error propagation:** Daily predictions become inputs for later days within each 28-day fold, so an error can influence subsequent forecasts.
4. **Demand spikes:** Smoothed historical features can lag sudden changes in demand.
5. **Model configuration change:** The final XGBoost retraining configuration differs from the one-year validation configuration. This should be considered when interpreting the final test result.
6. **No uncertainty interval:** The reported pipeline provides point forecasts; it does not quantify prediction intervals or forecast uncertainty.

Potential future work includes systematic hyperparameter search using validation data only, specialised methods for intermittent demand, segment-specific modelling, promotion/price-effect analysis, and prediction-interval estimation. The final holdout period should not be reused for further model selection if an unbiased test estimate is required.

## Environment

The notebooks were developed primarily for Google Colab. The recorded modelling environment included:

- LightGBM 4.6.0
- XGBoost 3.4.1
- NumPy
- pandas
- PyArrow
- Matplotlib
- Seaborn
- psutil

The final XGBoost training notebook used a CUDA-enabled XGBoost build on an NVIDIA Tesla T4 GPU. A CUDA-capable runtime is recommended for reproducing that final training stage. CPU execution may require substantial time and memory and may require configuration changes.

### Install Python dependencies

A starting dependency installation command is:

```bash
pip install numpy pandas matplotlib seaborn pyarrow lightgbm==4.6.0 xgboost==3.4.1 psutil
```

For the final training notebook, verify that the installed XGBoost build supports CUDA before setting `device="cuda"`. Google Colab's GPU runtime is the environment used for the final GPU training stage.

## Dataset and setup

1. Open the [Kaggle M5 Forecasting – Accuracy data page](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data).
2. Sign in to Kaggle and review/accept the competition rules.
3. Download the required competition files.
4. Prepare the project-compatible input files expected by the notebooks:
   - `data/raw/sales_clean.csv`
   - `data/raw/calendar_clean.csv`
   - `data/raw/sell_prices_clean.csv`
5. Keep raw and generated processed data out of Git. The notebooks generate large intermediate Parquet datasets and model/evaluation outputs locally.

The notebooks currently mount Google Drive and use this default project directory:

```python
project_dir = Path(
    "/content/drive/MyDrive/Orbit_Supply_Demand_Forecasting"
)
```

For a different Drive location, update `project_dir` consistently in the notebooks. Ensure that the directory contains `data/raw/` and that the required input filenames are present before starting.

## Google Colab and Google Drive Setup

The project notebooks were originally developed using Google Colab with Google Drive for data storage and intermediate file management.

Follow these steps to configure the project in your own Google Drive.

### Step 1: Upload the Project Folder

1. Download or clone this GitHub repository.
2. Upload the complete project folder to your Google Drive.
3. Maintain the original directory structure.

Expected Google Drive structure:

```text
MyDrive/
└── Orbit-Supply-Demand-Forecasting/
    ├── README.md
    ├── requirements.txt
    ├── notebooks/
    ├── data/
    │   ├── raw/
    │   └── processed/
    └── results/
```

### Step 2: Mount Google Drive

At the beginning of each notebook, mount your Google Drive:

```python
from google.colab import drive

drive.mount('/content/drive')
```

### Step 3: Configure the Project Path

The notebooks use a project directory variable to locate datasets and generated outputs.

Update the project path in the notebook setup cell:

```python
from pathlib import Path

project_dir = Path(
    "/content/drive/MyDrive/Orbit-Supply-Demand-Forecasting"
)
```

**Important:** Replace the directory name with the actual folder name and location in your Google Drive.

If the project folder is stored in a different location, update `project_dir` consistently in all four notebooks.

### Step 4: Prepare the Dataset

Download the M5 Forecasting – Accuracy dataset from Kaggle:

https://www.kaggle.com/competitions/m5-forecasting-accuracy/data

Prepare the project-compatible input files inside `data/raw/`:

```text
data/raw/
├── sales_clean.csv
├── calendar_clean.csv
└── sell_prices_clean.csv
```

Refer to [`data/raw/README.md`](data/raw/README.md) for dataset information and download instructions.

The original dataset and large processed files are not included in this GitHub repository.

### Step 5: Install Dependencies

Install the required Python packages:

```bash
pip install -r requirements.txt
```

The final XGBoost training stage was performed using a CUDA-enabled GPU runtime. A compatible GPU environment is recommended for reproducing that stage.

### Step 6: Verify the Project Setup

Before executing the notebooks, run the following code to check the required directories:

```python
required_paths = [
    project_dir / "data" / "raw",
    project_dir / "data" / "processed",
    project_dir / "notebooks",
    project_dir / "results"
]

for path in required_paths:
    print(f"{path}: {'Found' if path.exists() else 'Not Found'}")
```

Ensure that all required directories and input CSV files are available before starting the workflow.

### Running Outside Google Colab

The notebooks currently use Google Colab-specific Drive mounting. For local execution:

1. Install the dependencies from `requirements.txt`.
2. Remove or adapt the Colab-specific Drive mounting code.
3. Update `project_dir` to point to your local project directory.
4. Ensure that the required input datasets are available in `data/raw/`.

Some notebook paths and execution settings may need adjustment when running outside Google Colab.

## Running the notebooks

Run the notebooks in the following order:

1. **`01_Data_Audit_EDA_Preparation.ipynb`** — audit source data, perform EDA, prepare historical batches, and build initial training features.
2. **`02_Baseline_and_Modeling.ipynb`** — run the Seasonal Naive baseline and initial LightGBM modelling/evaluation.
3. **`03_Advanced_Modeling_and_Comparison.ipynb`** — build the one-year experiment, train and compare models, and save validation results.
4. **`04_Final_Model_and_Test_Evaluation.ipynb`** — extend features to the final training cutoff, train final XGBoost, and evaluate the corrected 17-fold holdout pipeline.

The notebooks are computationally intensive. The feature-generation and final-training stages require substantial RAM, disk space, and runtime. Run the notebooks sequentially and preserve generated intermediate files between stages.

## Reproducibility notes

- The repository contains notebooks and selected compact results; it does not contain the Kaggle source data, full feature matrices, all prediction-level Parquet files, or trained model binaries.
- A fresh run must obtain the dataset separately and regenerate the required intermediate files.
- The notebook paths were originally configured for Google Drive in Colab; update the project path if using another environment.
- The final reported XGBoost test results use date-specific SNAP values and non-negative clipped sales forecasts.
- In the final test, raw negative regression predictions were clipped to zero before they were used as forecasts and recursive history values.
- The reported test set was evaluated after correcting the SNAP feature logic. Earlier results from the static-SNAP implementation are not the final reported results.
- The model and results are for this project workflow and should not be interpreted as an official Kaggle leaderboard submission or competition rank.

## References

1. Kaggle. *M5 Forecasting – Accuracy*. University of Nicosia / Walmart forecasting competition dataset. [Competition data page](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data).
2. LightGBM documentation. [https://lightgbm.readthedocs.io/](https://lightgbm.readthedocs.io/).
3. XGBoost documentation. [https://xgboost.readthedocs.io/](https://xgboost.readthedocs.io/).
4. pandas documentation. [https://pandas.pydata.org/docs/](https://pandas.pydata.org/docs/).
5. PyArrow documentation. [https://arrow.apache.org/docs/python/](https://arrow.apache.org/docs/python/).

---

**Project:** ORBIT — Retail Supply-Demand Forecasting  
**Task:** Daily unit-sales forecasting at item–store level  
**Primary modelling approach:** Global gradient-boosted tree forecasting with recursive 28-day evaluation
