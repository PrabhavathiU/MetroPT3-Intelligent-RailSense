# 🚆 MetroPT3 Intelligent RailSense
### Industrial Sensor Analytics & Predictive Maintenance Using Machine Learning

<p align="center">
  <strong>Turning industrial sensor data into actionable maintenance insights.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange?logo=scikitlearn&logoColor=white" alt="Machine Learning"/>
  <img src="https://img.shields.io/badge/Data%20Analysis-Pandas%20%7C%20NumPy-blue" alt="Data Analysis"/>
  <img src="https://img.shields.io/badge/Status-In%20Progress-yellow" alt="Project Status"/>
</p>

---

## 📌 Project Overview

**MetroPT3 Intelligent RailSense** is an industrial sensor analytics and predictive maintenance project built using the MetroPT-3 dataset.

The project investigates how historical sensor measurements from a railway air production unit can be analysed to understand machine behaviour, identify unusual operating patterns, and explore the possibility of anticipating equipment failures.

Industrial machines continuously generate sensor readings such as pressure, temperature, and motor current. Analysing these measurements can help identify changes in operating conditions that may be associated with equipment failures.

This project follows a data-driven workflow involving data analysis, preprocessing, exploratory data analysis (EDA), feature engineering, machine learning data preparation, and predictive modelling.

The current implementation uses Logistic Regression as a baseline classification model. Additional machine learning models and performance comparisons are planned.

## 🎯 Project Objectives

- Analyse large-scale industrial sensor data.
- Understand machine operating behaviour through exploratory data analysis.
- Identify missing values, unusual readings, and potential anomalies.
- Create meaningful time-based and sensor-based features.
- Construct a future failure prediction target using reported failure event intervals.
- Develop machine learning classification models.
- Evaluate model performance, particularly its ability to identify rare failure-related observations.
- Investigate the potential of predictive maintenance using industrial sensor data.

## 📊 Dataset Information

**Dataset:** MetroPT-3 Dataset  
**Domain:** Railway transportation / Industrial equipment monitoring  
**Data Type:** Time-series sensor data  
**Dataset Size:** Approximately 1.5 million observations

The dataset contains measurements collected from an Air Production Unit (APU) installed in a metro train.

| Attribute | Details |
|---|---|
| Dataset | MetroPT-3 |
| Data format | CSV |
| Time period | February 2020 – September 2020 |
| Observations | Approximately 1.5 million |
| Data category | Industrial time-series sensor measurements |
| Prediction task | Failure-related binary classification |

### Important Sensor Measurements

| Sensor | Description |
|---|---|
| TP2 | Pressure measurement |
| TP3 | Pressure measurement |
| H1 | Pressure measurement |
| DV_pressure | Pressure measurement |
| Reservoirs | Reservoir pressure measurement |
| Oil_temperature | Oil temperature |
| Motor_current | Electric motor current |
| COMP | Compressor status/measurement |
| DV_eletric | Electrical valve measurement |
| Towers | Tower status/measurement |
| MPG | Pressure-related measurement |
| LPS | Low-pressure switch |
| Pressure_switch | Pressure switch measurement |
| Oil_level | Oil level measurement |
| Caudal_impulses | Flow-related measurement |

**Dataset source:** [UCI Machine Learning Repository – MetroPT-3 Dataset](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset)

The dataset is not included in this GitHub repository because the CSV files are large. Please obtain the original dataset from its official source before running the notebooks.

## ⚙️ Project Workflow

The project is organised into sequential stages.

### 1. Data Analysis

**Notebook:** `01_data_analysis.ipynb`

- Loaded and inspected the original dataset.
- Examined the number of rows and columns.
- Analysed data types and timestamp information.
- Inspected sensor measurements and missing values.
- Explored the overall structure of the dataset.

### 2. Data Preprocessing

**Notebook:** `02_data_preprocessing.ipynb`

- Performed initial data cleaning.
- Examined missing values.
- Prepared the dataset for further analysis.
- Generated a processed dataset for subsequent stages.

### 3. Exploratory Data Analysis (EDA)

**Notebook:** `03_EDA.ipynb`

Explored the behaviour and distribution of industrial sensor measurements.

Analysis included:

- Sensor distribution analysis.
- Histograms and boxplots.
- Time-series visualisation.
- Correlation analysis.
- Operating-state exploration.
- Missing-value investigation.
- Examination of unusual sensor behaviour and reported failure periods.

### 4. Feature Engineering

**Notebook:** `04_feature_engineering.ipynb`

Created additional features to capture temporal patterns and changes in sensor behaviour.

**Time-based features**

- `hour`
- `day_of_week`
- `month`
- `elapsed_seconds`

**Sensor change features**

Calculated differences between consecutive observations using `.diff()` for:

- TP2
- TP3
- Oil_temperature
- Motor_current
- Reservoirs

**Rolling statistical features**

Calculated six-observation rolling averages for the same five sensors.

These engineered features help represent changes and short-term trends that may not be obvious from individual sensor readings.

### 5. Machine Learning Data Preparation

**Notebook:** `05_ML_data_preparation.ipynb`

Prepared the dataset for supervised classification.

Key steps:

- Created a failure-period indicator using four reported event intervals.
- Constructed a binary target named `failure_next_30min`.
- Defined positive observations as those occurring within the 30-minute period immediately preceding one of the selected failure start times.
- Separated input features (`X`) and target (`y`).
- Removed rows containing missing engineered features.
- Applied chronological train-test splitting.
- Prepared numerical and categorical features for machine learning.

**Target variable:**

`failure_next_30min`

| Value | Meaning |
|---|---|
| 0 | Not within a selected 30-minute pre-event window |
| 1 | Within a selected 30-minute pre-event window |

**Important:** The target was constructed using reported failure event timestamps rather than supplied as an existing ground-truth prediction label. The selected event intervals require verification against the original dataset documentation. Therefore, the classification task is an exploratory prediction experiment.

### 6. Logistic Regression – Baseline Model

**Notebook:** `06_logistic_regression.ipynb`

Implemented Logistic Regression as the first baseline classification algorithm.

The modelling pipeline includes:

- Numerical missing-value imputation using median values.
- Numerical feature standardisation.
- Categorical missing-value imputation.
- One-hot encoding.
- Logistic Regression classification.
- Class weighting to address class imbalance.

**Model configuration**

- `class_weight="balanced"`
- `max_iter=1000`
- `random_state=42`

### Training and Testing Strategy

A chronological split was used to preserve the time order of observations.

| Dataset | Time period | Observations |
|---|---|---:|
| Training | February 1 – June 30, 2020 | 1,073,341 |
| Testing | July 1 – September 1, 2020 | 443,602 |

This approach evaluates the model on later observations rather than randomly mixing past and future records.

## 📈 Initial Model Results

The Logistic Regression baseline produced the following test results:

| Metric | Result |
|---|---:|
| Accuracy | 99.90% |
| True Negatives | 443,159 |
| False Positives | 262 |
| False Negatives | 181 |
| True Positives | 0 |
| Positive-class Recall | 0% |

### Interpretation

Although the model achieved approximately 99.90% accuracy, it failed to identify any of the 181 positive test observations.

This highlights a major challenge in the dataset: **extreme class imbalance**.

Only a very small proportion of observations belong to the positive prediction class. Consequently, accuracy alone is not a reliable measure of predictive performance.

Further work is required to investigate model behaviour, improve positive-class detection, and evaluate alternative approaches.

The current baseline should not be considered a successful failure prediction system.

## 🛠️ Technologies & Tools

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Jupyter Notebook | Interactive development and analysis |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| Scikit-learn | Preprocessing, modelling and evaluation |
| Git | Version control |
| GitHub | Project hosting and documentation |
| VS Code | Development environment |

## 📁 Repository Structure

```text
MetroPT3-Intelligent-RailSense/
│
├── analysis/
│   ├── 01_data_analysis.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_EDA.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_ML_data_preparation.ipynb
│   └── 06_logistic_regression.ipynb
│
├── .gitignore
└── README.md
```

**Note:** Dataset CSV files are excluded from version control because of their large file sizes. They must be obtained or generated locally before executing the notebooks.

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/PrabhavathiU/MetroPT3-Intelligent-RailSense.git
```

### 2. Navigate to the Project Folder

```bash
cd MetroPT3-Intelligent-RailSense
```

### 3. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter notebook
```

### 5. Download the Dataset

Obtain the MetroPT-3 dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset).

Place the original CSV in the appropriate local `data/` directory and reproduce the processed datasets by running the notebooks in sequence.

### 6. Run the Notebooks

Open Jupyter Notebook:

```bash
jupyter notebook
```

Run the notebooks in numerical order, starting with data analysis and proceeding through model development.

## 🔬 Future Improvements

The project is currently under development. Planned improvements include:

- Implementing Random Forest classification.
- Implementing Gradient Boosting classification.
- Comparing multiple machine learning algorithms.
- Investigating class imbalance and positive-class detection.
- Evaluating precision, recall, F1-score and Precision-Recall AUC.
- Investigating appropriate prediction thresholds using validation data.
- Improving feature selection and feature engineering.
- Analysing false positives and false negatives.
- Developing a consolidated model comparison report.
- Exploring a practical predictive maintenance alert workflow.

## 📌 Current Project Status

| Stage | Status |
|---|---|
| Data Analysis | Completed |
| Data Preprocessing | Completed |
| Exploratory Data Analysis | Completed |
| Feature Engineering | Completed |
| ML Data Preparation | Completed |
| Logistic Regression Baseline | Trained and evaluated |
| Random Forest | Planned / In progress |
| Gradient Boosting | Planned |
| Model Comparison | Planned |

## 👩‍💻 Author

**Prabhavathi U**

B.Tech – Artificial Intelligence and Data Science

- GitHub: [PrabhavathiU](https://github.com/PrabhavathiU)
- LinkedIn: [Prabhavathi U](https://www.linkedin.com/in/prabhavathi-udhayakumar-b969752a4/)

---

## ⭐ Project Note

This project is an ongoing exploration of industrial sensor analytics and machine learning for predictive maintenance.

Its objective is not only to build a classification model, but also to understand industrial sensor behaviour, investigate rare failure-related patterns, evaluate model limitations, and improve predictive performance through experimentation.

**Learning through data. Analysing machine behaviour. Exploring predictive maintenance.**
