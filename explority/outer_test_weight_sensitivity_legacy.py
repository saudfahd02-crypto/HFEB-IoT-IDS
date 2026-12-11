# Historical exploratory cell 20 (zero-based index) from author notebook.
# Requires preceding notebook state. Not the training-only validation evidence.

# ============================================================
# CELL 13: HFEM FUSION-WEIGHT SENSITIVITY ANALYSIS
# HFEB Framework - CICIoT2023
# Reviewer 1 - Comment 2
#
# COMPLETE 70% TRAINING / 30% TESTING
# NO INTERNAL VALIDATION USED
# NO ONE-HOT ENCODING
# NO RESAMPLING
# ============================================================

import os
import gc
import json
import time
import hashlib
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn

from pathlib import Path
from collections import Counter

SAVE_DIR = Path("HFEB_Reviewer_Revision")

SENSITIVITY_TEST_DIR = (
    SAVE_DIR / "HFEM_Weight_Sensitivity_70_30"
)

SENSITIVITY_TEST_DIR.mkdir(
    parents=True,
    exist_ok=True
)

cell_start = time.perf_counter()

print("=" * 75)
print("HFEB - HFEM FUSION-WEIGHT SENSITIVITY")
print("70% TRAINING / 30% TESTING")
print("=" * 75)

# ============================================================
# 1. FIXED WEIGHT CONFIGURATIONS
# ============================================================

SENSITIVITY_WEIGHTS = {

    "Proposed_HFEM": {
        "MI": 0.30, "RF": 0.35, "XGB": 0.35
    },

    "Equal_Weights": {
        "MI": 1/3, "RF": 1/3, "XGB": 1/3
    },

    "MI_Increased": {
        "MI": 0.40, "RF": 0.30, "XGB": 0.30
    },

    "RF_Increased": {
        "MI": 0.30, "RF": 0.40, "XGB": 0.30
    },

    "XGB_Increased": {
        "MI": 0.30, "RF": 0.30, "XGB": 0.40
    },

    "MI_Dominant": {
        "MI": 0.60, "RF": 0.20, "XGB": 0.20
    },

    "RF_Dominant": {
        "MI": 0.20, "RF": 0.60, "XGB": 0.20
    },

    "XGB_Dominant": {
        "MI": 0.20, "RF": 0.20, "XGB": 0.60
    }
}

SENSITIVITY_MODELS = ["DT", "RF"]

TOP_K_VALUES = [10, 20, 30, 40]

for name, weights in SENSITIVITY_WEIGHTS.items():

    assert all(
        w >= 0 for w in weights.values()
    )

    assert np.isclose(
        sum(weights.values()), 1.0
    )

sensitivity_weight_table = pd.DataFrame(
    SENSITIVITY_WEIGHTS
).T

print("\n[1] WEIGHT CONFIGURATIONS")

print(
    sensitivity_weight_table.to_string()
)

# ============================================================
# 2. COMPLETE 70/30 DATA VERIFICATION
# ============================================================

assert X_train_full.shape == (1_156_174, 43)
assert X_test_full.shape == (495_504, 43)

assert len(X_train_full) == len(y_train)
assert len(X_test_full) == len(y_test)

assert len(train_idx) == len(y_train)
assert len(test_idx) == len(y_test)

assert np.intersect1d(
    train_idx, test_idx
).size == 0

assert X_train_full.columns.tolist() == (
    X_test_full.columns.tolist()
)

assert np.array_equal(
    np.unique(y_train),
    np.arange(34)
)

assert np.array_equal(
    np.unique(y_test),
    np.arange(34)
)

assert len(hfem_component_scores_main) == 43

assert hfem_component_scores_main[
    "Feature"
].tolist() == X_train_full.columns.tolist()

assert np.isfinite(
    X_train_full.to_numpy()
).all()

assert np.isfinite(
    X_test_full.to_numpy()
).all()

print("\n[2] DATA VERIFICATION")

print("Training records:", len(X_train_full))
print("Testing records:", len(X_test_full))

print("Training shape:", X_train_full.shape)
print("Testing shape:", X_test_full.shape)

print("Training classes:", len(np.unique(y_train)))
print("Testing classes:", len(np.unique(y_test)))

print("Train-test overlap: 0")

print("Internal validation: Not used")

print("Feature ranking: Complete training partition")

# ============================================================
# 3. SAVE FIXED EXPERIMENTAL CONFIGURATION
# BEFORE CLASSIFIER TRAINING AND TEST EVALUATION
# ============================================================

sensitivity_test_configuration = {

    "experiment": "HFEM_weight_sensitivity_70_30",

    "scikit_learn_version": sklearn.__version__,

    "training_fraction": 0.70,

    "testing_fraction": 0.30,

    "split_seed": 42,

    "classifier_seed": ABLATION_SEED,

    "training_records": len(X_train_full),

    "testing_records": len(X_test_full),

    "number_of_classes": 34,

    "weight_configurations": SENSITIVITY_WEIGHTS,

    "proposed_weights": HFEM_WEIGHTS,

    "classifiers": SENSITIVITY_MODELS,

    "classifier_configurations": {

        name: create_ablation_model(name).get_params()

        for name in SENSITIVITY_MODELS
    },

    "top_k_values": TOP_K_VALUES,

    "feature_ranking_partition": "70_percent_training",

    "evaluation_partition": "30_percent_testing",

    "internal_validation_used": False,

    "one_hot_encoding": False,

    "resampling_applied": False,

    "class_weight": "balanced",

    "primary_metric": "Macro_F1",

    "feature_order": "original_dataset_column_order",

    "metric_units": "percentage",

    "difference_units": "percentage_points",

    "automatic_weight_optimization": False,

    "reference_weights_fixed": True
}

with open(

    SENSITIVITY_TEST_DIR /
    "Weight_Sensitivity_Configuration.json",

    "w"

) as file:

    json.dump(

        sensitivity_test_configuration,

        file,

        indent=4
    )

# ============================================================
# 4. GENERATE WEIGHTED RANKINGS FROM 70% TRAINING
# ============================================================

sensitivity_test_rankings = {}

sensitivity_test_subsets = {}

ranking_records = []

subset_records = []

sensitivity_test_plan = []

for config_name, weights in SENSITIVITY_WEIGHTS.items():

    # IMPORTANT:
    # Use main feature importance scores,
    # calculated from the complete training partition.

    ranking = calculate_fusion_ranking(

        hfem_component_scores_main,

        weights
    )

    sensitivity_test_rankings[config_name] = ranking

    subsets = extract_top_k_features(ranking)

    sensitivity_test_subsets[config_name] = subsets

    export_ranking = ranking.copy()

    export_ranking.insert(
        0, "Weight_Configuration", config_name
    )

    ranking_records.append(export_ranking)

    for k, features in subsets.items():

        ordered_features = canonical_feature_order(

            features,

            X_train_full.columns.tolist()
        )

        feature_key = tuple(ordered_features)

        feature_set_id = hashlib.sha256(

            json.dumps(
                ordered_features
            ).encode("utf-8")

        ).hexdigest()[:16]

        sensitivity_test_plan.append({

            "Weight_Configuration": config_name,

            "Top_K": k,

            "Features": ordered_features,

            "Feature_Key": feature_key,

            "Feature_Set_ID": feature_set_id
        })

        for rank, feature in enumerate(features, 1):

            subset_records.append({

                "Weight_Configuration": config_name,

                "Top_K": k,

                "Rank": rank,

                "Feature": feature
            })

# Verify the proposed ranking matches Cell 11
assert (

    sensitivity_test_rankings[
        "Proposed_HFEM"
    ]["Feature"].tolist()

    == hfem_ranking_main["Feature"].tolist()
)

assert (

    sensitivity_test_rankings[
        "Equal_Weights"
    ]["Feature"].tolist()

    == equal_ranking_main["Feature"].tolist()
)

assert len(sensitivity_test_plan) == 32

print("\n[3] COMPLETE TRAINING-BASED RANKINGS")

for config_name, subsets in (
    sensitivity_test_subsets.items()
):

    print("\nConfiguration:", config_name)

    for k, features in subsets.items():

        print(f"Top-{k}:", features)

# ============================================================
# 5. FEATURE-RANKING SENSITIVITY
# ============================================================

reference_ranking = sensitivity_test_rankings[
    "Proposed_HFEM"
]

reference_subsets = sensitivity_test_subsets[
    "Proposed_HFEM"
]

ranking_sensitivity_records = []

for config_name, ranking in (
    sensitivity_test_rankings.items()
):

    comparison = reference_ranking[
        ["Feature", "Fusion_Rank"]
    ].merge(

        ranking[
            ["Feature", "Fusion_Rank"]
        ],

        on="Feature",

        suffixes=("_Proposed", "_Alternative"),

        validate="one_to_one"
    )

    spearman = comparison[
        "Fusion_Rank_Proposed"
    ].corr(

        comparison["Fusion_Rank_Alternative"],

        method="spearman"
    )

    for k in TOP_K_VALUES:

        proposed_set = set(
            reference_subsets[k]
        )

        alternative_set = set(
            sensitivity_test_subsets[config_name][k]
        )

        common = len(
            proposed_set & alternative_set
        )

        union = len(
            proposed_set | alternative_set
        )

        ranking_sensitivity_records.append({

            "Weight_Configuration": config_name,

            "Top_K": k,

            "Spearman_Correlation": spearman,

            "Common_Features": common,

            "Overlap_Percentage": 100 * common / k,

            "Jaccard_Similarity": common / union,

            "Identical_Feature_Set":

                proposed_set == alternative_set,

            "Only_in_Proposed": ", ".join(

                sorted(proposed_set - alternative_set)
            ),

            "Only_in_Alternative": ", ".join(

                sorted(alternative_set - proposed_set)
            )
        })

ranking_sensitivity_test = pd.DataFrame(
    ranking_sensitivity_records
)

print("\n[4] FEATURE-RANKING SENSITIVITY")

print(

    ranking_sensitivity_test.to_string(

        index=False,

        float_format=lambda x: f"{x:.4f}"
    )
)

# ============================================================
# 6. PREPARE MAIN 70/30 EXPERIMENTAL PLAN
# ============================================================

# IMPORTANT:
# Do not reuse Cell 12 internal validation results.
# All classifiers must be trained again using 70%.
#
# Start with a completely new cache.

sensitivity_test_cache = {}

required_keys = {

    (model_name, entry["Feature_Key"])

    for model_name in SENSITIVITY_MODELS

    for entry in sensitivity_test_plan
}

nominal_configurations = (

    len(sensitivity_test_plan)

    * len(SENSITIVITY_MODELS)
)

actual_required_fits = len(required_keys)

print("\n[5] COMPUTATIONAL PLAN")

print("Weight configurations:", len(SENSITIVITY_WEIGHTS))

print("Classifiers:", SENSITIVITY_MODELS)

print("Top-K values:", TOP_K_VALUES)

print("Nominal evaluations:", nominal_configurations)

print("Actual model fits required:", actual_required_fits)

print(

    "Identical configurations to reuse:",

    nominal_configurations - actual_required_fits
)

print("Internal validation results reused: 0")

# Save the experimental plan
test_plan_table = pd.DataFrame([{

    "Weight_Configuration": entry["Weight_Configuration"],

    "Top_K": entry["Top_K"],

    "Feature_Set_ID": entry["Feature_Set_ID"],

    "Features": ", ".join(entry["Features"])

} for entry in sensitivity_test_plan])

test_plan_table.to_csv(

    SENSITIVITY_TEST_DIR / "Experimental_Plan.csv",

    index=False
)

# Save rankings before evaluation
pd.concat(

    ranking_records,

    ignore_index=True

).to_csv(

    SENSITIVITY_TEST_DIR / "Weight_Sensitivity_Rankings.csv",

    index=False
)

pd.DataFrame(subset_records).to_csv(

    SENSITIVITY_TEST_DIR / "Weight_Sensitivity_Subsets.csv",

    index=False
)

# ============================================================
# 7. TRAIN CLASSIFIERS ON 70% AND TEST ON 30%
# ============================================================

sensitivity_test_records = []

sensitivity_test_class_records = []

sensitivity_test_unique_fits = []

actual_fit_count = 0

current_configuration = 0

for model_name in SENSITIVITY_MODELS:

    for entry in sensitivity_test_plan:

        current_configuration += 1

        config_name = entry["Weight_Configuration"]

        k = entry["Top_K"]

        features = entry["Features"]

        feature_set_id = entry["Feature_Set_ID"]

        weights = SENSITIVITY_WEIGHTS[config_name]

        cache_key = (
            model_name,
            entry["Feature_Key"]
        )

        run_id = (
            f"{model_name}_70_30_{feature_set_id}"
        )

        print("\n" + "-" * 75)

        print(

            f"[{current_configuration}/"
            f"{nominal_configurations}]",

            model_name,

            config_name,

            f"Top-{k}"
        )

        # ----------------------------------------------------
        # Train new classifier
        # ----------------------------------------------------

        if cache_key not in sensitivity_test_cache:

            print("Training on complete 70% training data...")

            print("Training records:", len(X_train_full))

            print("Testing records:", len(X_test_full))

            # Reuse the generic evaluation FUNCTION from
            # Cell 12, not its internal validation results.
            #
            # Train on X_train_full.
            # Evaluate on X_test_full.

            result = evaluate_ablation_classifier(

                model_name,

                X_train_full,

                y_train,

                X_test_full,

                y_test,

                features
            )

            actual_fit_count += 1

            assert result["Metrics"][
                "Training_Records"
            ] == 1_156_174

            assert result["Metrics"][
                "Evaluation_Records"
            ] == 495_504

            # Save actual test predictions
            np.save(

                SENSITIVITY_TEST_DIR /
                f"test_predictions_{run_id}.npy",

                result["Predictions"]
            )

            # Save confusion matrix
            pd.DataFrame(

                result["Confusion_Matrix"],

                index=CLASS_NAMES,

                columns=CLASS_NAMES

            ).to_csv(

                SENSITIVITY_TEST_DIR /
                f"confusion_matrix_{run_id}.csv",

                index_label="True_Class"
            )

            # Save class-wise classification report
            result["Class_Report"].to_csv(

                SENSITIVITY_TEST_DIR /
                f"class_report_{run_id}.csv",

                index=False
            )

            # Save warning messages
            with open(

                SENSITIVITY_TEST_DIR /
                f"warnings_{run_id}.json",

                "w"

            ) as file:

                json.dump(

                    result["Warnings"],

                    file,

                    indent=4
                )

            # Keep only small objects in memory
            result.pop("Predictions")
            result.pop("Confusion_Matrix")

            sensitivity_test_cache[cache_key] = result

            sensitivity_test_unique_fits.append({

                "Classifier": model_name,

                "Feature_Set_ID": feature_set_id,

                "Run_ID": run_id,

                "Features": ", ".join(features),

                **result["Metrics"]
            })

            reused = False

        # ----------------------------------------------------
        # Reuse results only within the 70/30 experiment
        # ----------------------------------------------------

        else:

            result = sensitivity_test_cache[
                cache_key
            ]

            reused = True

            print("Identical feature set detected.")

            print("Reusing matched 70/30 test results.")

        # ----------------------------------------------------
        # Record test results
        # ----------------------------------------------------

        metrics = result["Metrics"]

        sensitivity_test_records.append({

            "Classifier": model_name,

            "Weight_Configuration": config_name,

            "MI_Weight": weights["MI"],

            "RF_Weight": weights["RF"],

            "XGB_Weight": weights["XGB"],

            "Top_K": k,

            "Feature_Set_ID": feature_set_id,

            "Run_ID": run_id,

            "Reused_Result": reused,

            **metrics
        })

        report = result["Class_Report"].copy()

        report.insert(0, "Top_K", k)

        report.insert(
            0,
            "Weight_Configuration",
            config_name
        )

        report.insert(0, "Classifier", model_name)

        report.insert(3, "Run_ID", run_id)

        sensitivity_test_class_records.append(
            report
        )

        print("\nTEST RESULTS (%)")

        print(

            "Accuracy:",

            round(metrics["Accuracy"], 4)
        )

        print(

            "Balanced Accuracy:",

            round(metrics["Balanced_Accuracy"], 4)
        )

        print(

            "Macro Precision:",

            round(metrics["Macro_Precision"], 4)
        )

        print(

            "Macro Recall:",

            round(metrics["Macro_Recall"], 4)
        )

        print(

            "Macro-F1:",

            round(metrics["Macro_F1"], 4)
        )

        print(

            "Weighted-F1:",

            round(metrics["Weighted_F1"], 4)
        )

        print(

            "Predicted classes:",

            metrics["Predicted_Classes"]
        )

        print(

            "Training time:",

            round(metrics["Training_Time_Seconds"], 2),

            "seconds"
        )

        print(

            "Prediction time:",

            round(metrics["Prediction_Time_Seconds"], 4),

            "seconds"
        )

        # Save partial results after each configuration
        pd.DataFrame(

            sensitivity_test_records

        ).to_csv(

            SENSITIVITY_TEST_DIR /
            "Weight_Sensitivity_Partial_Results.csv",

            index=False
        )

        gc.collect()

# ============================================================
# 8. COMPLETE 70/30 TEST RESULTS
# ============================================================

sensitivity_test_results = pd.DataFrame(

    sensitivity_test_records
)

sensitivity_test_classwise = pd.concat(

    sensitivity_test_class_records,

    ignore_index=True
)

sensitivity_test_fits = pd.DataFrame(

    sensitivity_test_unique_fits
)

assert len(sensitivity_test_results) == 64

assert len(sensitivity_test_classwise) == 64 * 34

assert actual_fit_count == actual_required_fits

assert sensitivity_test_results[
    "Training_Records"
].eq(1_156_174).all()

assert sensitivity_test_results[
    "Evaluation_Records"
].eq(495_504).all()

display_columns = [

    "Classifier",

    "Weight_Configuration",

    "Top_K",

    "Accuracy",

    "Balanced_Accuracy",

    "Macro_Precision",

    "Macro_Recall",

    "Macro_F1",

    "Weighted_F1",

    "Predicted_Classes",

    "Reused_Result"
]

print("\n[6] COMPLETE 70/30 TEST RESULTS (%)")

print(

    sensitivity_test_results[
        display_columns
    ].to_string(

        index=False,

        float_format=lambda x: f"{x:.4f}"
    )
)

# ============================================================
# 9. TEST MACRO-F1 COMPARISON TABLE
# ============================================================

sensitivity_test_macro_f1 = (

    sensitivity_test_results.pivot(

        index=["Classifier", "Top_K"],

        columns="Weight_Configuration",

        values="Macro_F1"
    )

    .reindex(
        columns=list(SENSITIVITY_WEIGHTS)
    )
)

print("\n[7] TEST MACRO-F1 WEIGHT COMPARISON (%)")

print(

    sensitivity_test_macro_f1.to_string(

        float_format=lambda x: f"{x:.4f}"
    )
)

# ============================================================
# 10. DIFFERENCES RELATIVE TO PROPOSED HFEM
# ============================================================

reference_metrics = sensitivity_test_results.loc[

    sensitivity_test_results["Weight_Configuration"]
    == "Proposed_HFEM",

    [

        "Classifier",

        "Top_K",

        "Macro_F1",

        "Balanced_Accuracy",

        "Accuracy",

        "Weighted_F1",

        "Feature_Set_ID"
    ]

].rename(columns={

    "Macro_F1": "Proposed_Macro_F1",

    "Balanced_Accuracy": "Proposed_Balanced_Accuracy",

    "Accuracy": "Proposed_Accuracy",

    "Weighted_F1": "Proposed_Weighted_F1",

    "Feature_Set_ID": "Proposed_Feature_Set_ID"
})

sensitivity_test_deltas = (

    sensitivity_test_results.merge(

        reference_metrics,

        on=["Classifier", "Top_K"],

        validate="many_to_one"
    )
)

for metric in [

    "Macro_F1",

    "Balanced_Accuracy",

    "Accuracy",

    "Weighted_F1"
]:

    sensitivity_test_deltas[
        f"Delta_{metric}_pp"
    ] = (

        sensitivity_test_deltas[metric]

        - sensitivity_test_deltas[
            f"Proposed_{metric}"
        ]
    )

sensitivity_test_deltas[
    "Identical_Feature_Set"
] = (

    sensitivity_test_deltas["Feature_Set_ID"]

    == sensitivity_test_deltas[
        "Proposed_Feature_Set_ID"
    ]
)

identical_results = sensitivity_test_deltas.loc[

    sensitivity_test_deltas["Identical_Feature_Set"]
]

for metric in [

    "Macro_F1",

    "Balanced_Accuracy",

    "Accuracy",

    "Weighted_F1"
]:

    assert np.allclose(

        identical_results[f"Delta_{metric}_pp"],

        0
    )

print("\n[8] DIFFERENCES FROM PROPOSED HFEM (pp)")

print(

    sensitivity_test_deltas[[

        "Classifier",

        "Weight_Configuration",

        "Top_K",

        "Proposed_Macro_F1",

        "Macro_F1",

        "Delta_Macro_F1_pp",

        "Identical_Feature_Set"

    ]].to_string(

        index=False,

        float_format=lambda x: f"{x:.4f}"
    )
)

# ============================================================
# 11. SENSITIVITY RANGE
# ============================================================

range_records = []

for (model_name, k), group in (

    sensitivity_test_results.groupby(

        ["Classifier", "Top_K"]
    )
):

    proposed = group.loc[

        group["Weight_Configuration"]
        == "Proposed_HFEM",

        "Macro_F1"

    ].iloc[0]

    best_observed = group["Macro_F1"].max()

    worst_observed = group["Macro_F1"].min()

    best_configs = group.loc[

        np.isclose(

            group["Macro_F1"],

            best_observed,

            rtol=0,

            atol=1e-10
        ),

        "Weight_Configuration"

    ].tolist()

    range_records.append({

        "Classifier": model_name,

        "Top_K": k,

        "Proposed_Macro_F1": proposed,

        "Best_Observed_Macro_F1": best_observed,

        "Worst_Observed_Macro_F1": worst_observed,

        "Mean_Macro_F1": group["Macro_F1"].mean(),

        "Range_pp": best_observed - worst_observed,

        "Best_Minus_Proposed_pp":
            best_observed - proposed,

        "Best_Observed_Configurations":
            ", ".join(best_configs),

        "Unique_Feature_Sets":
            group["Feature_Set_ID"].nunique()
    })

sensitivity_test_range = pd.DataFrame(

    range_records
)

print("\n[9] TEST WEIGHT-SENSITIVITY RANGE")

print(

    sensitivity_test_range.to_string(

        index=False,

        float_format=lambda x: f"{x:.4f}"
    )
)

# ============================================================
# 12. PROPOSED HFEM VS EQUAL WEIGHTS
# ============================================================

hfem_equal_test_comparison = (

    sensitivity_test_deltas.loc[

        sensitivity_test_deltas["Weight_Configuration"]
        == "Equal_Weights"

    ].copy()
)

hfem_equal_test_comparison["HFEM_Minus_Equal_pp"] = (

    hfem_equal_test_comparison["Proposed_Macro_F1"]

    - hfem_equal_test_comparison["Macro_F1"]
)

print("\n[10] PROPOSED HFEM VS EQUAL WEIGHTS")

print(

    hfem_equal_test_comparison[[

        "Classifier",

        "Top_K",

        "Proposed_Macro_F1",

        "Macro_F1",

        "HFEM_Minus_Equal_pp",

        "Identical_Feature_Set"

    ]].to_string(

        index=False,

        float_format=lambda x: f"{x:.4f}"
    )
)

# ============================================================
# 13. SELECTED RARE-ATTACK PERFORMANCE
# ============================================================

RARE_ATTACKS = [

    "Backdoor_Malware",

    "BrowserHijacking",

    "CommandInjection",

    "DictionaryBruteForce",

    "Recon-PingSweep",

    "SqlInjection",

    "Uploading_Attack",

    "XSS"
]

sensitivity_test_rare = (

    sensitivity_test_classwise.loc[

        sensitivity_test_classwise["Class"].isin(
            RARE_ATTACKS
        )

    ].copy()
)

sensitivity_test_rare_summary = (

    sensitivity_test_rare.groupby(

        [

            "Classifier",

            "Weight_Configuration",

            "Top_K"
        ],

        as_index=False
    )

    .agg(

        Rare_Class_Mean_Recall=("Recall", "mean"),

        Rare_Class_Mean_F1=("F1", "mean"),

        Rare_Class_Count=("Class", "nunique"),

        Total_Rare_Support=("Support", "sum")
    )
)

print("\n[11] SELECTED RARE-ATTACK TEST PERFORMANCE")

print(

    sensitivity_test_rare_summary.to_string(

        index=False,

        float_format=lambda x: f"{x:.4f}"
    )
)

# ============================================================
# 14. COMPUTATIONAL COST
# ============================================================

sensitivity_test_cost = (

    sensitivity_test_fits.groupby(

        "Classifier",

        as_index=False
    )

    .agg(

        Actual_Model_Fits=("Run_ID", "count"),

        Total_Training_Seconds=(

            "Training_Time_Seconds",

            "sum"
        ),

        Total_Prediction_Seconds=(

            "Prediction_Time_Seconds",

            "sum"
        )
    )
)

print("\n[12] COMPUTATIONAL COST")

print(

    sensitivity_test_cost.to_string(

        index=False
    )
)

# ============================================================
# 15. CLASSIFIER WARNING AUDIT
# ============================================================

warning_counts = Counter()

for result in sensitivity_test_cache.values():

    for message in result["Warnings"]:

        warning_counts[message] += 1

warning_audit_test = pd.DataFrame([

    {

        "Warning_Message": message,

        "Occurrences": count
    }

    for message, count in warning_counts.items()

], columns=["Warning_Message", "Occurrences"])

print("\n[13] CLASSIFIER WARNING AUDIT")

if warning_audit_test.empty:

    print("No Python warnings captured.")

else:

    print(

        warning_audit_test.to_string(

            index=False
        )
    )

# ============================================================
# 16. TEST PERFORMANCE VISUALIZATION
# ============================================================

for model_name in SENSITIVITY_MODELS:

    plot_table = sensitivity_test_macro_f1.loc[

        model_name
    ]

    fig, ax = plt.subplots(

        figsize=(12, 6)
    )

    for config_name in SENSITIVITY_WEIGHTS:

        ax.plot(

            plot_table.index,

            plot_table[config_name],

            marker="o",

            linewidth=(

                3.0 if config_name == "Proposed_HFEM"

                else 1.5
            ),

            linestyle=(

                "-" if config_name == "Proposed_HFEM"

                else "--"
            ),

            label=config_name
        )

    ax.set_title(

        f"HFEM Weight Sensitivity - {model_name}\n"

        "70% Training / 30% Testing",

        fontsize=14,

        fontweight="bold"
    )

    ax.set_xlabel(

        "Number of Selected Features"
    )

    ax.set_ylabel(

        "Test Macro-F1 (%)"
    )

    ax.set_xticks(TOP_K_VALUES)

    ax.grid(

        linestyle="--",

        alpha=0.3
    )

    ax.legend(

        loc="best",

        ncol=2,

        fontsize=9
    )

    plt.tight_layout()

    fig.savefig(

        SENSITIVITY_TEST_DIR /
        f"HFEM_weight_sensitivity_{model_name}_70_30.png",

        dpi=300,

        bbox_inches="tight"
    )

    fig.savefig(

        SENSITIVITY_TEST_DIR /
        f"HFEM_weight_sensitivity_{model_name}_70_30.pdf",

        bbox_inches="tight"
    )

    plt.show()

    plt.close(fig)

# ============================================================
# 17. MACRO-F1 HEATMAP
# ============================================================

for model_name in SENSITIVITY_MODELS:

    heatmap_table = (

        sensitivity_test_macro_f1.loc[model_name].T
    )

    values = heatmap_table.to_numpy()

    fig, ax = plt.subplots(

        figsize=(9, 7)
    )

    image = ax.imshow(

        values,

        cmap="viridis",

        aspect="auto"
    )

    ax.set_xticks(

        np.arange(len(TOP_K_VALUES))
    )

    ax.set_xticklabels(

        [f"Top-{k}" for k in TOP_K_VALUES]
    )

    ax.set_yticks(

        np.arange(len(heatmap_table.index))
    )

    ax.set_yticklabels(

        heatmap_table.index
    )

    threshold = (

        values.min() + values.max()

    ) / 2

    for i in range(values.shape[0]):

        for j in range(values.shape[1]):

            ax.text(

                j,

                i,

                f"{values[i, j]:.4f}",

                ha="center",

                va="center",

                color=(

                    "black"

                    if values[i, j] > threshold

                    else "white"
                )
            )

    ax.set_title(

        f"HFEM Weight Sensitivity - {model_name}\n"

        "Test Macro-F1 (%)",

        fontsize=14,

        fontweight="bold"
    )

    fig.colorbar(

        image,

        ax=ax,

        label="Macro-F1 (%)"
    )

    plt.tight_layout()

    fig.savefig(

        SENSITIVITY_TEST_DIR /
        f"HFEM_weight_heatmap_{model_name}_70_30.png",

        dpi=300,

        bbox_inches="tight"
    )

    fig.savefig(

        SENSITIVITY_TEST_DIR /
        f"HFEM_weight_heatmap_{model_name}_70_30.pdf",

        bbox_inches="tight"
    )

    plt.show()

    plt.close(fig)

# ============================================================
# 18. SAVE COMPLETE EXPERIMENTAL RESULTS
# ============================================================

output_tables = {

    "Weight_Sensitivity_Test_Results.csv":

        sensitivity_test_results,

    "Weight_Sensitivity_Test_Classwise.csv":

        sensitivity_test_classwise,

    "Weight_Sensitivity_Rank_Overlap.csv":

        ranking_sensitivity_test,

    "Weight_Sensitivity_Test_Deltas_pp.csv":

        sensitivity_test_deltas,

    "Weight_Sensitivity_Test_Range.csv":

        sensitivity_test_range,

    "HFEM_Equal_Weight_Test_Comparison.csv":

        hfem_equal_test_comparison,

    "Weight_Sensitivity_Rare_Attacks.csv":

        sensitivity_test_rare,

    "Weight_Sensitivity_Rare_Summary.csv":

        sensitivity_test_rare_summary,

    "Weight_Sensitivity_Unique_Fits.csv":

        sensitivity_test_fits,

    "Weight_Sensitivity_Computational_Cost.csv":

        sensitivity_test_cost,

    "Classifier_Warning_Audit.csv":

        warning_audit_test
}

for filename, table in output_tables.items():

    table.to_csv(

        SENSITIVITY_TEST_DIR / filename,

        index=False
    )

sensitivity_test_macro_f1.to_csv(

    SENSITIVITY_TEST_DIR /
    "Weight_Sensitivity_Test_Macro_F1.csv"
)

sensitivity_weight_table.to_csv(

    SENSITIVITY_TEST_DIR /
    "Weight_Configurations.csv"
)

with open(

    SENSITIVITY_TEST_DIR /
    "Weight_Sensitivity_Feature_Subsets.json",

    "w"

) as file:

    json.dump(

        sensitivity_test_subsets,

        file,

        indent=4
    )

# Save test labels and indices for reproducibility
np.save(

    SENSITIVITY_TEST_DIR /
    "test_true_labels.npy",

    y_test
)

np.save(

    SENSITIVITY_TEST_DIR /
    "test_record_indices.npy",

    test_idx
)

np.save(

    SENSITIVITY_TEST_DIR /
    "train_record_indices.npy",

    train_idx
)

elapsed_time = time.perf_counter() - cell_start

# Save observed computational summary separately
run_summary = {

    "nominal_configurations": nominal_configurations,

    "actual_model_fits": actual_fit_count,

    "reused_configurations":
        nominal_configurations - actual_fit_count,

    "classwise_result_rows":
        len(sensitivity_test_classwise),

    "elapsed_time_seconds": elapsed_time
}

with open(

    SENSITIVITY_TEST_DIR /
    "Weight_Sensitivity_Run_Summary.json",

    "w"

) as file:

    json.dump(

        run_summary,

        file,

        indent=4
    )

# ============================================================
# 19. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)

print("CELL 13 COMPLETED SUCCESSFULLY")

print("=" * 75)

print("Experiment: 70% Training / 30% Testing")

print("Training records:", len(X_train_full))

print("Testing records:", len(X_test_full))

print("Number of classes:", 34)

print("Weight configurations:", len(SENSITIVITY_WEIGHTS))

print("Classifiers:", SENSITIVITY_MODELS)

print("Nominal evaluations:", nominal_configurations)

print("Actual model fits:", actual_fit_count)

print(

    "Reused configurations:",

    nominal_configurations - actual_fit_count
)

print(

    "Class-wise results:",

    len(sensitivity_test_classwise)
)

print("Proposed HFEM weights:", HFEM_WEIGHTS)

print("Elapsed seconds:", round(elapsed_time, 2))

print("Elapsed minutes:", round(elapsed_time / 60, 2))

print("Internal validation: Not used.")

print("Previous validation results: Not reused.")

print("One-hot encoding: Not used.")

print("Resampling: Not applied.")

print("Original HFEM weights unchanged.")

print("No test-driven weight optimization.")

print("\nResults saved to:", SENSITIVITY_TEST_DIR)

print("=" * 75)
