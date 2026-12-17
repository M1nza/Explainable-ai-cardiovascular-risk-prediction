
# Explainable Machine Learning Models for Cardiovascular Risk Prediction

![Python](https://img.shields.io/badge/Python-3.9-3776AB?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange)
![XAI](https://img.shields.io/badge/Explainable%20AI-SHAP%20%7C%20LIME-purple)
![CTGAN](https://img.shields.io/badge/Synthetic%20Data-CTGAN-blue)
![Flask](https://img.shields.io/badge/Flask-Web%20Application-black?logo=flask)
![ROC-AUC](https://img.shields.io/badge/CAD%20ROC--AUC-0.931-brightgreen)
![Research](https://img.shields.io/badge/Research-MSc%20Dissertation-blue)
![Domain](https://img.shields.io/badge/Domain-Healthcare%20AI-red)

## Overview

An end-to-end Explainable Artificial Intelligence (XAI) framework for cardiovascular risk prediction, integrating machine learning, synthetic data augmentation, probability calibration, statistical validation and interactive prediction visualisation.

The project systematically investigates the effectiveness, interpretability and reliability of machine learning models across two distinct cardiovascular prediction tasks:

- Heart Failure (HF) mortality prognosis.
- Coronary Artery Disease (CAD) diagnosis.

Five machine learning algorithms were developed and evaluated using repeated stratified cross-validation, with SHAP and LIME applied to investigate model behaviour and feature contributions.

Unlike conventional classification projects focused primarily on predictive accuracy, this research incorporates probability calibration, clinical utility assessment, explanation agreement, subgroup evaluation and statistical significance testing.

An interactive Flask-based dashboard was developed as a research proof of concept to demonstrate real-time predictions, explainability visualisations and risk stratification.

## Project Highlights

- Two distinct cardiovascular prediction tasks.
- Five machine learning algorithms.
- CTGAN-based synthetic tabular data augmentation.
- Clinically motivated feature engineering.
- 5 × 3 repeated stratified cross-validation.
- Quantitative SHAP and LIME comparison.
- Probability calibration using Platt scaling and isotonic regression.
- Clinical utility evaluation using NRI, IDI and Decision Curve Analysis.
- Bootstrap confidence intervals and statistical significance testing.
- Demographic subgroup performance analysis.
- Percentile-based risk stratification.
- Interactive full-stack prediction dashboard.
- CAD diagnostic ROC-AUC of 0.931.

## Research Objectives

1. Develop and benchmark machine learning models for cardiovascular prediction.

2. Investigate differences between diagnostic and prognostic prediction tasks.

3. Evaluate model discrimination, probability calibration and potential clinical utility.

4. Quantitatively compare SHAP and LIME explanations.

5. Investigate the impact of synthetic data augmentation on model performance.

6. Assess the alignment of model-identified features with established cardiovascular risk factors.

7. Develop an interactive dashboard integrating prediction and explainability.

## System Architecture

```mermaid
flowchart TD
    A[Cardiovascular Datasets] --> B[Exploratory Data Analysis]
    B --> C[Stratified Data Splitting]

    C --> D[Heart Failure Dataset]
    C --> E[CAD Dataset]

    D --> F[CTGAN Training Data Augmentation]
    F --> G[Feature Engineering]
    E --> G

    G --> H[Feature Scaling]
    H --> I[Model Training]

    I --> J[Logistic Regression]
    I --> K[Random Forest]
    I --> L[XGBoost]
    I --> M[LightGBM]
    I --> N[Multilayer Perceptron]

    J --> O[Model Evaluation]
    K --> O
    L --> O
    M --> O
    N --> O

    O --> P[Probability Calibration]
    O --> Q[SHAP and LIME]
    O --> R[Clinical Utility Analysis]
    O --> S[Statistical Validation]

    P --> T[Risk Stratification]
    Q --> U[Flask Backend]
    T --> U

    U --> V[Interactive Web Dashboard]
```

## Datasets

Two publicly available cardiovascular datasets were used to investigate model performance across diagnostic and prognostic tasks.

| Characteristic | Heart Failure | CAD Diagnosis |
|---|---|---|
| Data source | UCI Machine Learning Repository | Kaggle |
| Original samples | 299 | 918 |
| Original features | 12 | 11 |
| Augmented dataset size | 999 | Not augmented |
| Prediction task | Mortality prognosis | Disease diagnosis |
| Target variable | DEATH_EVENT | HeartDisease |
| Classification type | Binary | Binary |

### Dataset 1: Heart Failure Mortality

The heart failure dataset contains demographic and clinical measurements associated with patient outcomes.

Key variables include:

- Age.
- Ejection fraction.
- Serum creatinine.
- Serum sodium.
- Creatinine phosphokinase.
- Anaemia.
- Diabetes.
- High blood pressure.
- Smoking status.
- Follow-up time.

### Dataset 2: Coronary Artery Disease Diagnosis

The CAD dataset combines cardiovascular records from multiple heart disease populations.

Key variables include:

- Age and sex.
- Chest pain type.
- Resting blood pressure.
- Cholesterol.
- Resting ECG.
- Maximum heart rate.
- Exercise-induced angina.
- ST-segment depression.
- ST-segment slope.

## Data Preprocessing

The preprocessing pipeline was designed to support reproducible model development and minimise data leakage.

Implemented procedures include:

- Exploratory data analysis.
- Class distribution analysis.
- Feature correlation analysis.
- Stratified dataset partitioning.
- Synthetic training data augmentation.
- Clinically motivated feature engineering.
- Numerical feature standardisation.
- Training-derived scaling parameters.
- Held-out model evaluation.

### Data Splitting

| Dataset Partition | Proportion |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Testing | 15% |

A fixed random seed of 42 was used to support reproducibility.

## Synthetic Data Augmentation

Conditional Tabular Generative Adversarial Networks (CTGAN) were used to investigate class imbalance and sample-size limitations in the heart failure dataset.

The augmentation process increased the reported dataset size from 299 to 999 records.

CTGAN was selected to investigate its ability to preserve relationships between clinical variables and generate synthetic tabular observations.

### Key Findings

- Synthetic data augmentation improved reported model stability.
- Correlation similarity exceeded 0.95 for continuous variables.
- Augmentation did not produce a meaningful improvement in ROC-AUC.
- Synthetic observations cannot introduce genuinely new clinical information.

Synthetic records are not equivalent to additional independently recruited patients.

## Clinical Feature Engineering

Domain-informed features were engineered using established cardiovascular risk factors and clinical scoring approaches.

### Heart Failure Features

| Feature | Description |
|---|---|
| eGFR | Estimated glomerular filtration rate |
| SHFM-inspired score | Simplified Seattle Heart Failure Model proxy |
| Age-EF interaction | Interaction between age and ejection fraction |
| Creatinine clearance | Estimated renal filtration measurement |

### CAD Features

| Feature | Description |
|---|---|
| Duke-inspired score | Exercise-testing-inspired composite feature |
| Cardiac risk score | Weighted cardiovascular risk factors |
| Rate-pressure product | Maximum heart rate multiplied by resting blood pressure |
| Weighted ST depression | Engineered ST-segment feature |

The engineered scores are research approximations rather than independently validated implementations of clinical scoring systems.

## Machine Learning Models

Five machine learning algorithms were implemented and benchmarked.

| Model | Methodology |
|---|---|
| Logistic Regression | Interpretable linear classification baseline |
| Random Forest | Bagged decision tree ensemble |
| XGBoost | Regularised gradient boosting |
| LightGBM | Leaf-wise gradient boosting |
| Multilayer Perceptron | Feedforward neural network |

The selected algorithms provide a comparison between linear models, tree-based ensembles and neural networks.

## Hyperparameter Optimisation

Model configurations were investigated using grid search and randomised search combined with repeated stratified cross-validation.

### Cross-Validation Configuration

| Parameter | Configuration |
|---|---|
| Cross-validation | Repeated stratified K-fold |
| Folds | 5 |
| Repetitions | 3 |
| Total evaluation folds | 15 |
| Primary selection metric | ROC-AUC |
| Secondary consideration | Calibration performance |
| Random seed | 42 |

Hyperparameter optimisation investigated regularisation strength, tree depth, estimator count, learning rate, leaf count and neural network architecture.

## Model Evaluation Framework

The evaluation methodology extends beyond conventional classification accuracy.

### Discrimination

- ROC-AUC.
- Precision-Recall AUC.
- Sensitivity.
- Specificity.
- Matthews Correlation Coefficient.

### Probability Calibration

- Brier Score.
- Expected Calibration Error (ECE).
- Calibration slope.
- Hosmer-Lemeshow goodness-of-fit test.
- Calibration curves.

### Clinical Utility

- Net Reclassification Improvement (NRI).
- Integrated Discrimination Improvement (IDI).
- Decision Curve Analysis (DCA).

### Statistical Validation

- Bootstrap confidence intervals.
- Bootstrap significance testing.
- McNemar's test.
- Bonferroni correction.
- Statistical power analysis.
- Events-per-variable analysis.

### Explainability Evaluation

- Spearman rank correlation.
- Jaccard similarity.
- Feature-ranking agreement.
- Clinical feature alignment.
- Demographic subgroup performance.

## Model Performance

### Heart Failure Mortality Prediction

| Model | ROC-AUC |
|---|---:|
| Logistic Regression | 0.629 |
| Random Forest | 0.614 |
| XGBoost — Calibrated | **0.642** |
| LightGBM | 0.634 |
| Multilayer Perceptron | 0.569 |

Calibrated XGBoost achieved the highest observed ROC-AUC for the mortality prediction task.

### Coronary Artery Disease Diagnosis

| Model | ROC-AUC |
|---|---:|
| Logistic Regression | 0.915 |
| Random Forest | 0.926 |
| XGBoost | 0.929 |
| LightGBM | **0.931** |
| Multilayer Perceptron | 0.911 |

LightGBM achieved the highest observed discrimination for the CAD diagnosis task.

### Selected Model Results

| Metric | HF — XGBoost | CAD — LightGBM |
|---|---:|---:|
| ROC-AUC | 0.642 | 0.931 |
| 95% AUC confidence interval | 0.556–0.727 | 0.882–0.971 |
| Brier Score | 0.214 | 0.105 |
| Expected Calibration Error | 0.008 | 0.089 |
| Calibration slope | 1.22 | 4.13 |
| Sensitivity | 0.423 | 0.816 |
| Specificity | 0.806 | 0.936 |
| Cross-validation ROC-AUC | 0.649 ± 0.050 | 0.921 ± 0.021 |

The results demonstrate substantially stronger discrimination for CAD diagnosis than heart failure mortality prognosis within the evaluated datasets.

The observed differences between individual algorithms were not statistically significant after multiple-comparison correction.

## Probability Calibration

Probability calibration was investigated to assess agreement between model predictions and observed outcomes.

### Heart Failure: Platt Scaling

Platt scaling was applied to XGBoost predictions to improve probability calibration.

| Metric | Result |
|---|---:|
| Initial Hosmer-Lemeshow p-value | 0.001 |
| Post-calibration p-value | 0.585 |
| Expected Calibration Error | 0.008 |
| Calibration slope | 1.22 |

The calibrated model demonstrated improved agreement between predicted probabilities and observed outcomes in the reported evaluation.

### CAD: Calibration Limitations

Although LightGBM achieved strong discrimination, its probability estimates exhibited substantial miscalibration.

Platt scaling and isotonic regression were investigated, but calibration remained challenging.

A percentile-based risk stratification framework was therefore developed to demonstrate how ranking information could be presented without relying directly on uncalibrated absolute probabilities.

## Explainable Artificial Intelligence

Two post-hoc explainability techniques were implemented to investigate individual predictions and global feature importance.

### SHAP

SHapley Additive exPlanations were used to quantify individual feature contributions to model predictions.

Implemented approaches include:

- TreeExplainer for tree-based models.
- KernelExplainer for linear and neural network models.
- Global feature importance analysis.
- Local prediction explanations.
- SHAP summary visualisations.

### LIME

Local Interpretable Model-agnostic Explanations were used to approximate model behaviour around individual predictions through local surrogate models.

LIME explanations were compared with SHAP explanations generated for corresponding observations.

### Quantitative SHAP-LIME Comparison

| Metric | Heart Failure | CAD Diagnosis |
|---|---:|---:|
| Spearman rank correlation | 0.727 | 0.776 |
| Spearman p-value | 0.011 | 0.003 |
| Top-10 Jaccard similarity | 0.818 | 0.818 |
| Shared top-10 features | 9/10 | 9/10 |
| Reported clinical alignment | 100% | 100% |

The results demonstrate strong feature-ranking agreement between the two explanation techniques within the study.

Agreement and clinical alignment support interpretability but do not independently establish causal relationships or explanation fidelity.

## Important Predictive Features

### Heart Failure Mortality

- Follow-up time.
- Creatinine phosphokinase.
- Serum creatinine.
- Age.
- Estimated glomerular filtration rate.
- Ejection fraction.
- Creatinine clearance.
- Serum sodium.
- SHFM-inspired score.

### Coronary Artery Disease

- ST-segment slope.
- Cardiac risk score.
- Chest pain type.
- Duke-inspired score.
- ST-segment depression.
- Sex.
- Exercise-induced angina.
- Rate-pressure product.
- Maximum heart rate.

Feature importance was compared with established cardiovascular risk factors to investigate the clinical plausibility of model explanations.

## Clinical Utility Analysis

Model performance was evaluated using additional decision-oriented metrics.

### Net Reclassification Improvement

NRI was used to investigate whether machine learning models improved risk classification compared with clinical reference approaches.

### Integrated Discrimination Improvement

IDI was used to evaluate differences in predicted risk separation between event and non-event groups.

### Decision Curve Analysis

DCA was used to estimate potential net benefit across different decision thresholds.

### Key Findings

- CAD models demonstrated positive reclassification improvement relative to the selected clinical logistic regression reference.
- Heart failure mortality models did not demonstrate statistically significant reclassification improvement over the SHFM-inspired reference.
- Improved model complexity does not necessarily translate into improved clinical usefulness.
- Clinical utility should be evaluated separately from predictive discrimination.

## Risk Stratification

A three-tier percentile-based risk stratification framework was developed for the CAD model.

| Risk Category | Percentile Range | Observed Disease Rate |
|---|---|---:|
| Low | Below 25th percentile | 11.4% |
| Intermediate | 25th–75th percentile | 55.9% |
| High | Above 75th percentile | 97.1% |

These values represent observed disease prevalence within the evaluated research cohort.

They are not independently validated clinical thresholds or personalised disease probabilities.

## Interactive Dashboard

A full-stack web application was developed to demonstrate the integration of machine learning predictions and explainable AI.

### Dashboard Features

- Interactive clinical feature input.
- Heart failure mortality prediction.
- Coronary artery disease prediction.
- Real-time model inference.
- SHAP explanation visualisation.
- LIME explanation visualisation.
- Feature contribution analysis.
- Percentile-based risk stratification.
- Responsive web interface.

### Application Architecture

```mermaid
flowchart LR
    A[User Interface] --> B[Flask Backend]
    B --> C[Input Preprocessing]
    C --> D[Trained ML Models]
    D --> E[Prediction Output]
    D --> F[SHAP and LIME]
    E --> G[Risk Stratification]
    F --> H[Explanation Visualisation]
    G --> I[Dashboard]
    H --> I
```

The dashboard is a research prototype demonstrating explainable machine learning integration rather than a clinically approved diagnostic application.

## Technology Stack

| Technology | Application |
|---|---|
| Python 3.9 | Core development |
| Pandas | Data processing and analysis |
| NumPy | Numerical computation |
| Scikit-learn | Machine learning and evaluation |
| XGBoost | Gradient boosting |
| LightGBM | Gradient boosting |
| CTGAN | Synthetic tabular data generation |
| SHAP | Model explainability |
| LIME | Local prediction explanations |
| Flask | Web application backend |
| HTML | Frontend structure |
| CSS | Interface styling |
| JavaScript | Interactive frontend functionality |

## Key Research Contributions

### 1. Dual-Task Cardiovascular Evaluation

A systematic comparison of machine learning performance across cardiovascular diagnosis and mortality prognosis.

### 2. Comprehensive Evaluation Framework

Integration of predictive discrimination, probability calibration, clinical utility and statistical validation within a unified research methodology.

### 3. Quantitative Explainability Assessment

Comparison of SHAP and LIME using feature-ranking correlation, feature overlap and clinical alignment.

### 4. Synthetic Data Investigation

Evaluation of CTGAN augmentation and its influence on model stability and predictive performance.

### 5. Risk Stratification Framework

Investigation of percentile-based risk grouping as an alternative presentation of poorly calibrated model outputs.

### 6. Research Dashboard

Integration of trained models, prediction outputs and explanation visualisations into an interactive full-stack application.

## Key Findings

- CAD diagnosis achieved strong predictive discrimination with a ROC-AUC of 0.931.
- Heart failure mortality prediction achieved more modest discrimination with a ROC-AUC of 0.642.
- Platt scaling improved heart failure probability calibration.
- High ROC-AUC does not necessarily imply reliable probability estimates.
- SHAP and LIME demonstrated strong feature-ranking agreement.
- CTGAN augmentation improved reported stability without meaningful AUC improvement.
- More complex models did not demonstrate significant reclassification improvement for heart failure mortality.
- Explainability, calibration and statistical validation are essential considerations in healthcare-oriented machine learning research.

## Engineering and Data Science Concepts

This project demonstrates practical implementation of:

- Supervised machine learning.
- Binary classification.
- Healthcare data analytics.
- Exploratory data analysis.
- Feature engineering.
- Synthetic data generation.
- Generative adversarial networks.
- Ensemble learning.
- Neural networks.
- Hyperparameter optimisation.
- Repeated stratified cross-validation.
- Probability calibration.
- Explainable artificial intelligence.
- Statistical hypothesis testing.
- Bootstrap confidence intervals.
- Subgroup performance analysis.
- Model interpretation.
- Full-stack machine learning application development.

## Limitations

- Limited original heart failure dataset size.
- Low statistical power for the mortality prediction task.
- Absence of independent external clinical validation.
- Persistent CAD probability miscalibration.
- Limited availability of additional clinical biomarkers.
- Synthetic data does not replace independent patient observations.
- Potential generalisation limitations across different patient populations.
- Follow-up time requires careful assessment for outcome leakage and availability at prediction time.
- Subgroup performance consistency does not establish comprehensive algorithmic fairness.
- Dashboard usability and clinical effectiveness require further evaluation.


