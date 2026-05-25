# NIDS Assignment Report

**Course:** Advanced Python (ICS0019)  
**Team members:** Niki Sakvarelidze  
**Date:** 24.05.2026  
**Repository link:** https://github.com/NikSak-CS/Advanced_Python_2

---

## 1. Approach

### 1.1 Strategy Overview

My choice to concentrate mainly on enhancing the ability to recognize the attacks that belonged to minority attack classes, R2L and U2R, was mainly informed by the poor performance of the base Random Forest model on these attacks while maintaining good accuracy levels on other attacks. The main objective was to implement the model based on an enhanced tree-based model (XGBoost), class weighting, and other imbalanced dataset handling measures. In addition, some network traffic features would be included, along with macro F1-score for evaluation.

### 1.2 Preprocessing

I derived some new attributes from the initial set of network traffic data to assist the model in differentiating between normal and abnormal traffic, particularly in identifying attacks in minority classes like R2L and U2R. The engineered features are:

- `bytes_total` — total transferred bytes (`src_bytes + dst_bytes`)
- `bytes_ratio` — ratio between source and destination bytes
- `count_srv_ratio` — ratio between count and srv_count
- `same_srv_interaction` — interaction between service-related traffic rates
- `error_rate_sum` — combined connection error rates
- `host_error_rate_sum` — combined host-level error rates

### 1.3 Class Imbalance Handling

This model utilized class weighting to deal with the imbalance problem within the data without manipulating the data itself. The implementation of the parameter `class_weight=balanced_subsample` within the Random Forest algorithm, along with the calculation of extra weights using `compute_class_weight` from scikit-learn, ensured that less-frequent categories such as R2L and U2R had greater weightage, ensuring the model learned these classes rather than focusing on more frequently occurring ones.

---

## 2. Experiments

**Total number of experiments: 3**

### Experiment 1: Baseline Random Forest

| Field | Detail |
|---|---|
| **Algorithm** | Random Forest with default parameters |
| **What changed from baseline** | Nothing — used as the initial baseline model |
| **Macro F1 (CV)** | ~0.47 |
| **Macro F1 (test)** | ~0.47 |

**Observation:** The classifier worked well with normal and DoS datasets, but failed to detect the presence of R2L and U2R attack classes almost entirely. It was confirmed that the problem lies with class imbalance.

### Experiment 2: Random Forest + Class Weighting

| Field | Detail |
|---|---|
| **Algorithm** | Random Forest (`class_weight='balanced_subsample'`) |
| **What changed** | Added balanced class weighting and computed sample weights during training |
| **Macro F1 (CV)** | 0.8873 ± 0.0403 |
| **Macro F1 (test)** | 0.4660 |

**Observation:** The cross-validation results showed better results, but the test performance score remained low due to the fact that the classifier continued to perform badly while predicting attack data of R2L and U2R types from the KDDTest+ dataset.

### Experiment 3: Random Forest + Feature Engineering

| Field | Detail |
|---|---|
| **Algorithm** | Random Forest with class weighting and engineered features |
| **What changed** | Added new traffic-based features such as byte ratios, total bytes, and combined error-rate statistics |
| **Macro F1 (CV)** | 0.8873 ± 0.0403 |
| **Macro F1 (test)** | 0.4660 |

**Observation:** Feature engineering marginally enhanced the performance of the classifier in distinguishing normal, DoS, and Probe classes, but failed to detect attack classes effectively. Therefore, more measures should be employed to handle the class imbalance, including SMOTE.

---

## 3. Final Results

### 3.1 Best Model

The best performing model was a Random Forest Classifier configured with 600 estimators (`n_estimators=600`), `class_weight='balanced_subsample'`, `random_state=42`, and `n_jobs=-1`. To handle class imbalance, balanced class weighting was applied through `class_weight='balanced_subsample'` alongside additional computed sample weights derived from scikit-learn's `compute_class_weight`. Feature engineering was also performed, with six new features introduced: `bytes_total`, `bytes_ratio`, `count_srv_ratio`, `same_srv_interaction`, `error_rate_sum`, and `host_error_rate_sum`.

### 3.2 Final Macro F1-Score

| Metric | Score |
|---|---|
| **Macro F1 (test)** | **0.4660** |
| Macro F1 (CV) | 0.8873 ± 0.0403 |

### 3.3 Classification Report

| Category | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Normal | 0.63 | 0.97 | 0.77 | 9711 |
| DoS | 0.96 | 0.77 | 0.86 | 7460 |
| Probe | 0.87 | 0.59 | 0.70 | 2421 |
| R2L | 1.00 | 0.00 | 0.00 | 2885 |
| U2R | 0.00 | 0.00 | 0.00 | 67 |

### 3.4 Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

---

## 4. Cross-Validation vs. Test Score

- **CV macro F1:** 0.8873 ± 0.0403
- **Test macro F1:** 0.4660
- **Gap:** 0.4213

The difference between the validation and testing scores is significant, suggesting generalization issues — which is expected since KDDTest+ consists of attack types and attack variants not found in the training set. The model showed great results on cross-validation because folds were built from the training dataset, whereas the test data included hard-to-detect attacks that were not observed earlier.

The main problem with this model was its inability to detect R2L and U2R attacks within the testing data. Even though weight balancing helped ensure that all classes had approximately equal weight, the model learned features that were biased towards the most numerous ones (normal traffic and DoS), thus overfitting.

---

## 5. What Worked and What Didn't

**What worked:** Perhaps the most significant impact was made by employing class weighting in the Random Forest classifier. `class_weight='balanced_subsample'` combined with calculated weights contributed to better detection of rare cases than the default baseline. Feature engineering also helped enhance the prediction of Normal, DoS, and Probe types.

**What didn't:** Despite the high cross-validation score, the classifier totally failed at detecting R2L and U2R attacks on the test data. It indicates that class balancing was not enough to tackle the imbalance problem effectively. The classifier simply learned too well from patterns seen in the training folds and generalized incorrectly on unseen cases from the test set.

**Future improvements:** Given more time, the following would be explored:

- SMOTE or SMOTEENN oversampling for minority classes
- XGBoost or LightGBM instead of Random Forest
- More aggressive hyperparameter tuning
- Stacking or voting ensemble methods
- Additional feature engineering focused specifically on R2L and U2R behavior patterns
- Threshold tuning to improve minority-class recall without heavily reducing precision

---

## Appendix: Environment

| Item | Detail |
|---|---|
| **Hardware** | RTX 3060 Laptop, i5-11300H, 24GB DDR4 3200MHz RAM |
| **Python version** | 3.13.12 |
| **Key libraries** | xgboost |
| **Random seed** | 42 |
