# HFEB-IoT-IDS
Official implementation of the Hybrid Feature Engineering and Adaptive Multi-Level Attack-Aware Balancing Framework for Multiclass IoT Intrusion Detection.
# HFEB-IoT-IDS

## A Hybrid Feature Engineering and Adaptive Multi-Level Attack-Aware Balancing Framework for Multiclass IoT Intrusion Detection

### Authors

- Fahad Almutairi
- Mahmoud Elkhouly
- Ahmed Hesham

Faculty of Computer and Artificial Intelligence,
Capital University, Cairo, Egypt.

## 1. Overview

This repository accompanies the research paper entitled:

**"A Hybrid Feature Engineering and Adaptive Multi-Level Attack-Aware Balancing Framework for Multiclass IoT Intrusion Detection."**

The proposed Hybrid Feature Engineering and Balancing (HFEB) framework addresses two major challenges in multiclass IoT intrusion detection:

- Redundant feature representations.
- Severe multiclass attack imbalance.

The framework integrates hybrid feature selection and class-frequency-aware resampling under a training-partition-controlled experimental protocol.

## 2. Proposed Framework

### 2.1 Hybrid Feature Engineering Module (HFEM)

HFEM combines three feature-importance criteria:

- Mutual Information (MI)
- Random Forest (RF) importance
- XGBoost gain-based importance

The normalised importance scores are combined using fixed heuristic fusion weights:

| Method | Weight |
|---|---:|
| Mutual Information | 0.30 |
| Random Forest | 0.35 |
| XGBoost | 0.35 |

The resulting rankings are used to construct four feature subsets:

- Top-10
- Top-20
- Top-30
- Top-40

### 2.2 Adaptive Multi-Level Attack-Aware Hybrid Balancing (AMAHB)

AMAHB assigns class-specific target populations according to the relative class frequencies observed in the training partition.

| Class tier | Relative frequency | Nominal target fraction |
|---|---|---:|
| Extreme Minority | R < 0.01 | 0.10 |
| Minority | 0.01 <= R < 0.10 | 0.30 |
| Medium | 0.10 <= R < 0.50 | 0.40 |
| Majority | R >= 0.50 | 0.60 |

Target fractions are relative to the largest original training class. Integer flooring and class-preservation rules are applied as described in the manuscript.

The resampling strategy incorporates:

- Borderline SMOTE (borderline-1)
- Conditional Random Oversampling (ROS)
- Random Undersampling (RUS)

All resampling operations are restricted to training data.

## 3. Dataset

The experiments use a constructed subset of the CICIoT2023 benchmark.

Official dataset:
https://www.unb.ca/cic/datasets/iotdataset-2023.html

### Dataset Summary

| Property | Value |
|---|---:|
| Original sampled records | 2,801,229 |
| Exact duplicates removed | 1,149,551 |
| Deduplicated records | 1,651,678 |
| Number of classes | 34 |
| Original input features | 46 |
| Retained input features | 43 |
| Original training records | 1,156,174 |
| Testing records | 495,504 |
| Training records after AMAHB | 2,273,166 |
| Training/testing ratio | 70/30 |
| Primary split seed | 42 |
| Resampling seed | 45 |

The test partition retains its original class distribution throughout the matched experiments.

The historical sampling script specifies a nominal per-file, per-class sampling fraction of 6%. Exact correspondence between the historical source files and the supplied sampled dataset has not been independently established.

## 4. Evaluated Classifiers

Six machine-learning classifiers are evaluated:

1. Decision Tree
2. Random Forest
3. Extra Trees
4. XGBoost
5. LightGBM
6. AdaBoost

Each classifier is evaluated before and after AMAHB across the four HFEM feature-subset sizes.

## 5. Representative Experimental Results

### Primary Experiment (Seed 42)

| Classifier | Features | Before AMAHB Macro-F1 (%) | After AMAHB Macro-F1 (%) | Change (pp) |
|---|---|---:|---:|---:|
| Decision Tree | Top-30 | 84.2976 | 86.1595 | +1.8619 |
| Decision Tree | Top-40 | 84.6628 | 86.6375 | +1.9747 |
| Random Forest | Top-30 | 83.6795 | 82.8249 | -0.8547 |
| Random Forest | Top-40 | 83.0690 | 83.0087 | -0.0603 |
| XGBoost | Top-30 | 74.6762 | 84.6725 | +9.9963 |
| XGBoost | Top-40 | 75.5313 | 84.8471 | +9.3157 |

AMAHB improved Macro-F1 in 18 of the 24 primary experimental configurations.

### Multi-Seed Robustness Analysis

Split seeds: 35, 42, 45, and 50.

| Classifier | Features | Mean Macro-F1 change (pp) |
|---|---|---:|
| Decision Tree | Top-30 | +1.9302 |
| Decision Tree | Top-40 | +1.6863 |
| Random Forest | Top-30 | -0.0896 |
| Random Forest | Top-40 | +0.0627 |
| XGBoost | Top-30 | +9.0688 |
| XGBoost | Top-40 | +9.0191 |

The multi-seed results are interpreted descriptively because the random holdout partitions contain overlapping observations.

## 6. Additional Experimental Analyses

The research includes:

- HFEM component ablation.
- Fusion-weight sensitivity analysis.
- Full-feature comparisons.
- Conventional resampling comparisons.
- AMAHB component ablation.
- Class-weight interaction analysis.
- Computational-cost evaluation.
- LightGBM and AdaBoost configuration diagnostics.
- Multi-seed robustness analysis.
- Rare-class recall uncertainty estimation.

The detailed results are reported in the manuscript and Supplementary Tables S1-S14.

## 7. Planned Repository Structure

```text
HFEB-IoT-IDS/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── .gitignore
├── notebooks/
├── src/
├── data_preparation/
├── configs/
├── results/
├── ablation/
├── robustness/
├── supplementary/
└── docs/
```

## 8. Experimental Environment

The recorded revised experimental environment includes:

- Python
- NumPy
- pandas
- scikit-learn
- XGBoost
- LightGBM
- imbalanced-learn

Exact environment versions and installation instructions will be provided in the repository's dependency files after verification.

## 9. Reproducibility

The reproducibility materials are intended to include:

- Dataset preparation scripts.
- Training and testing split indices.
- Feature rankings and selected feature identities.
- Classifier and resampler configurations.
- Random seed settings.
- Experimental results and classification reports.
- Ablation and sensitivity results.
- Computational-cost measurements.
- Seed-level predictions and uncertainty analysis.
- Supplementary tables.

Complete execution instructions and versioned research artifacts will be provided as part of the repository release.

## 10. Limitations

The findings represent within-dataset exploratory benchmarking.

The proposed weighted feature fusion and AMAHB resampling policy do not consistently outperform all simpler alternatives.

AMAHB adapts to training class frequencies rather than changing attack behaviour during online inference.

External benchmark transfer, independent device-level evaluation, systematic AMAHB threshold sensitivity, peak memory consumption, and end-to-end deployment efficiency have not been established.

## 11. Citation

Fahad Almutairi, Mahmoud Elkhouly, and Ahmed Hesham.

"A Hybrid Feature Engineering and Adaptive Multi-Level Attack-Aware Balancing Framework for Multiclass IoT Intrusion Detection."

Full publication and DOI information will be added when available.

## 12. License

Code licensing information will be added following author approval.

## 13. Repository Status

Research reproducibility repository under preparation for journal review.
