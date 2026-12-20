# Explainable Cardiovascular Risk Prediction

An MSc Data Science dissertation studying two distinct questions: coronary artery disease diagnosis and mortality prognosis for people with heart failure. The notebooks compare predictive discrimination, probability calibration, statistical uncertainty and model explanations.

```mermaid
flowchart LR
    A["Heart failure records"] --> B["Pre-generated CTGAN augmentation"]
    B --> D["Feature engineering and stratified splits"]
    C["Heart disease dataset"] --> D
    D --> E["Feature selection and five model families"]
    E --> F["Repeated stratified CV and held-out evaluation"]
    F --> G["Calibration, SHAP and LIME"]
    F --> H["Decision curves, thresholds and subgroup analysis"]
```

## Study design

| Task | Target | Notebook input |
| --- | --- | --- |
| Prognosis | Heart failure mortality | Heart Failure Clinical Records, expanded from 299 to 999 rows by the augmentation workflow |
| Diagnosis | Coronary artery disease | Heart disease data with 918 records |

[final.ipynb](final.ipynb) uses 70/15/15 stratified splits, performs feature selection and compares logistic regression, random forest, XGBoost, LightGBM and a multilayer perceptron. It runs repeated stratified cross-validation with five folds and three repeats. Mortality model calibration uses Platt scaling on the validation split. Held-out analyses include bootstrap intervals, explanation agreement, decision curves and subgroup checks.

## Historical held-out results

| Measure | Mortality · calibrated XGBoost | Diagnosis · LightGBM |
| --- | ---: | ---: |
| ROC-AUC | 0.6423 | 0.9312 |
| Expected calibration error | 0.0081 | 0.0886 |
| Calibration slope | 1.22 | 4.13 |
| SHAP–LIME top-10 Jaccard similarity | 0.8182 | 0.8182 |

The mortality model showed modest discrimination despite a low estimated calibration error. The diagnosis model ranked cases better in its own task and showed overconfidence. The explanation overlap measures shared feature rankings under the experiment's settings. It does not establish causal relevance.

## Explore or reproduce

1. Open [final.ipynb](final.ipynb) to review the saved plots, metric tables and model-card output.
2. For a rerun, use Jupyter with the packages imported in the notebook, including scikit-learn, imbalanced-learn, XGBoost, LightGBM, SHAP and LIME. Point the `DATA_DIR` setting at the repository data. The repository has no pinned environment for the full analysis.
3. [augment.ipynb](augment.ipynb) documents CTGAN generation from `Data_1.csv`. Its dependency cells change installed package versions, so use an isolated environment if regenerating the augmented data.

The historical project description mentions a Flask dashboard prototype. The checkout contains the notebook and data, with no dashboard application to launch.

## Research limitations

The mortality input is augmented before the recorded train/validation/test split. Its held-out score therefore does not establish performance on an untouched, independently collected patient cohort. The analyses are retrospective. Calibration and clinical utility estimates depend on the study population and thresholds. This repository is for research and education only and must not be used to make medical decisions.

*MSc Data Science dissertation · Heriot-Watt University, Dubai.*
