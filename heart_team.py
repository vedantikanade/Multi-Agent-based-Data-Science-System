"""Reproducible skill-guided agent team for the Kaggle 2022 BRFSS table."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent


def load_skill(name: str) -> dict:
    path = ROOT / "skills" / name / "SKILL.md"
    content = path.read_text(encoding="utf-8")
    if not content.startswith("---\n"):
        raise ValueError(f"Invalid skill contract: {path}")
    header, separator, body = content[4:].partition("\n---\n")
    if not separator or not body.strip():
        raise ValueError(f"Invalid skill frontmatter/body: {path}")
    metadata = yaml.safe_load(header)
    contract = metadata.get("metadata", {}).get("contract")
    if metadata.get("name") != name or not isinstance(contract, dict):
        raise ValueError(f"Invalid skill name or executable contract: {path}")
    return {"path": str(path.relative_to(ROOT)),
            "sha256": hashlib.sha256(content.encode()).hexdigest(),
            "contract": contract}


DATA_SKILL = load_skill("data-audit")
FEATURE_SKILL = load_skill("feature-review")
MODEL_SKILL = load_skill("model-and-evaluate")
TARGET = DATA_SKILL["contract"]["target"]
NUMERIC = FEATURE_SKILL["contract"]["numeric"]
CATEGORICAL = FEATURE_SKILL["contract"]["categorical"]
FEATURES = NUMERIC + CATEGORICAL
FORBIDDEN = set(FEATURE_SKILL["contract"]["forbidden"])
SEED = MODEL_SKILL["contract"]["seed"]
SKILLS = {"data_audit": DATA_SKILL, "feature_review": FEATURE_SKILL,
          "modeling": MODEL_SKILL, "evaluation_critic": MODEL_SKILL}


class DataAuditAgent:
    def run(self, path: Path) -> tuple[pd.DataFrame, dict]:
        frame = pd.read_csv(path)
        contract = DATA_SKILL["contract"]
        if TARGET not in frame or (contract["reject_missing_target"] and frame[TARGET].isna().any()):
            raise ValueError("Target is absent or has missing values")
        labels = set(frame[TARGET].unique())
        if labels != set(contract["labels"]):
            raise ValueError(f"Expected Yes/No target; found {labels}")
        missing_features = sorted(set(FEATURES) - set(frame.columns))
        if missing_features:
            raise ValueError(f"Required features absent: {missing_features}")
        duplicate_count = int(frame.duplicated().sum())
        analysis_frame = frame.drop_duplicates().copy()
        report = {
            "agent": "data_audit",
            "decision": "go",
            "raw_rows": int(len(frame)),
            "analysis_rows": int(len(analysis_frame)),
            "raw_columns": list(frame.columns),
            "target_counts": {str(k): int(v) for k, v in frame[TARGET].value_counts().items()},
            "missing_by_selected_column": {
                c: int(frame[c].isna().sum()) for c in FEATURES + [TARGET]
            },
            "exact_full_row_duplicates": duplicate_count,
            "duplicate_policy": "Remove exact full-row repeats before splitting to prevent identical records in both sets; these could also represent distinct respondents with the same answers.",
        }
        return analysis_frame, report


class FeatureReviewAgent:
    def run(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, dict]:
        selected = set(FEATURES)
        if selected & FORBIDDEN or TARGET in selected:
            raise ValueError("Feature contract contains target or prohibited diagnosis/care field")
        if len(selected) != len(FEATURES):
            raise ValueError("Duplicate feature in allowlist")
        x = frame.loc[:, FEATURES].copy()
        for column in NUMERIC:
            x[column] = pd.to_numeric(x[column], errors="coerce")
        y = frame[TARGET].eq(DATA_SKILL["contract"]["labels"][1]).astype(int)
        report = {
            "agent": "feature_review",
            "decision": "go",
            "question": "Classify reported prior heart attack from concurrent survey responses",
            "selected": FEATURES,
            "explicitly_excluded": sorted(FORBIDDEN - {TARGET}),
            "unreviewed_fields_excluded": sorted(set(frame.columns) - selected - {TARGET}),
            "limitations": "Cross-sectional associations; no prospective or causal claim.",
        }
        return x, y, report


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("numeric", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]), NUMERIC),
            ("categorical", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore")),
            ]), CATEGORICAL),
        ]
    )


def candidates() -> dict[str, Pipeline]:
    return {
        "majority_baseline": Pipeline([
            ("preprocess", make_preprocessor()),
            ("model", DummyClassifier(strategy="most_frequent")),
        ]),
        "logistic_regression": Pipeline([
            ("preprocess", make_preprocessor()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
        ]),
        "random_forest": Pipeline([
            ("preprocess", make_preprocessor()),
            ("model", RandomForestClassifier(
                n_estimators=100, min_samples_leaf=5, max_features="sqrt",
                class_weight="balanced_subsample", random_state=SEED, n_jobs=-1,
            )),
        ]),
    }


SCORING = {
    "accuracy": "accuracy",
    "average_precision": "average_precision",
    "roc_auc": "roc_auc",
    "balanced_accuracy": "balanced_accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": "f1",
}


class ModelingAgent:
    def run(self, x: pd.DataFrame, y: pd.Series, sample: int) -> tuple[Pipeline, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, dict]:
        contract = MODEL_SKILL["contract"]
        sampled = False
        if sample and len(x) > sample:
            x, _, y, _ = train_test_split(x, y, train_size=sample, stratify=y, random_state=SEED)
            sampled = True
        x_dev, x_test, y_dev, y_test = train_test_split(
            x, y, test_size=contract["test_fraction"], stratify=y, random_state=SEED
        )
        cv = StratifiedKFold(n_splits=contract["cv_folds"], shuffle=True, random_state=SEED)
        results = {}
        for name, model in candidates().items():
            scores = cross_validate(model, x_dev, y_dev, cv=cv, scoring=SCORING, n_jobs=1)
            results[name] = {
                metric: {"mean": round(float(scores[f"test_{metric}"].mean()), 5),
                         "std": round(float(scores[f"test_{metric}"].std()), 5)}
                for metric in SCORING
            }
        winner = max(
            (name for name in results if name != "majority_baseline"),
            key=lambda name: results[name][contract["selection_metric"]]["mean"],
        )
        fitted = candidates()[winner].fit(x_dev, y_dev)
        report = {
            "agent": "modeling",
            "decision": "go",
            "sampling": {"raw_rows": int(len(y)) if not sampled else None,
                         "used_rows": int(len(y)), "sample_limit": sample,
                         "stratified_before_split": sampled},
            "split": {"method": f"stratified random {1-contract['test_fraction']:.0%}/{contract['test_fraction']:.0%}", "seed": SEED,
                      "development_rows": int(len(y_dev)), "holdout_rows": int(len(y_test)),
                      "development_positive_rate": round(float(y_dev.mean()), 5),
                      "holdout_positive_rate": round(float(y_test.mean()), 5)},
            "cross_validation": {"folds": contract["cv_folds"], "selection_metric": contract["selection_metric"],
                                 "scores": results},
            "selected_model": winner,
        }
        return fitted, x_dev, y_dev, x_test, y_test, report


class EvaluationCriticAgent:
    def run(self, model: Pipeline, x_dev: pd.DataFrame, y_dev: pd.Series,
            x_test: pd.DataFrame, y_test: pd.Series, report: dict) -> tuple[dict, list[list[int]], tuple]:
        if set(x_dev.index) & set(x_test.index):
            raise ValueError("Development/hold-out row overlap")
        if list(x_dev.columns) != FEATURES or list(x_test.columns) != FEATURES:
            raise ValueError("Feature allowlist violated")
        if not isinstance(model, Pipeline) or not isinstance(model.named_steps["preprocess"], ColumnTransformer):
            raise ValueError("Preprocessing is not inside the fitted pipeline")
        if report["selected_model"] == "majority_baseline":
            raise ValueError("Baseline selected as candidate")
        # This is the only point at which hold-out labels are used for scoring.
        probability = model.predict_proba(x_test)[:, 1]
        prediction = model.predict(x_test)
        curve = precision_recall_curve(y_test, probability)
        matrix = confusion_matrix(y_test, prediction, labels=[0, 1])
        metrics = {
            "accuracy": accuracy_score(y_test, prediction),
            "average_precision": average_precision_score(y_test, probability),
            "roc_auc": roc_auc_score(y_test, probability),
            "balanced_accuracy": balanced_accuracy_score(y_test, prediction),
            "precision": precision_score(y_test, prediction, zero_division=0),
            "recall": recall_score(y_test, prediction, zero_division=0),
            "f1": f1_score(y_test, prediction, zero_division=0),
        }
        return {
            "agent": "evaluation_critic", "decision": "go",
            "checks": ["disjoint row indices", "allowlisted columns only",
                       "preprocessing inside pipeline", "selection based on development CV",
                       "hold-out scored once"],
            "holdout_metrics": {k: round(float(v), 5) for k, v in metrics.items()},
            "confusion_matrix": {"labels": ["No", "Yes"], "values": matrix.tolist()},
            "holdout_positive_rate": round(float(y_test.mean()), 5),
        }, matrix, curve


def run(data: Path, output: Path, sample: int = 0) -> dict:
    skills = SKILLS
    frame, audit = DataAuditAgent().run(data)
    x, y, feature_review = FeatureReviewAgent().run(frame)
    model, x_dev, y_dev, x_test, y_test, modeling = ModelingAgent().run(x, y, sample)
    modeling["sampling"]["raw_rows"] = audit["raw_rows"]
    modeling["sampling"]["analysis_rows"] = audit["analysis_rows"]
    evaluation, matrix, curve = EvaluationCriticAgent().run(
        model, x_dev, y_dev, x_test, y_test, modeling
    )
    result = {
        "source": "https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease",
        "data_file": data.name,
        "data_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
        "skill_contracts": skills,
        "handoffs": [audit, feature_review, modeling, evaluation],
        "caveats": ["Retrospective, self-reported outcome; not future risk or clinical diagnosis.",
                    "Complete-case Kaggle file may introduce selection bias.",
                    "Survey weights are not applied; metrics describe this sample, not population prevalence."],
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=["No", "Yes"])
    display.plot(cmap="Blues", colorbar=False)
    plt.title("Untouched hold-out: reported heart attack")
    plt.tight_layout()
    plt.savefig(output / "confusion_matrix.png", dpi=160)
    plt.close()

    counts = audit["target_counts"]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["No", "Yes"], [counts["No"], counts["Yes"]], color=["#4472a6", "#d07438"])
    ax.bar_label(bars, labels=[f"{counts[label]:,}" for label in ("No", "Yes")], padding=3)
    ax.set_ylim(0, max(counts.values()) * 1.12)
    ax.set_ylabel("Respondents")
    ax.set_title("Reported prior heart attack: source class balance")
    fig.tight_layout()
    fig.savefig(output / "class_balance.png", dpi=160)
    plt.close(fig)

    scores = modeling["cross_validation"]["scores"]
    names = list(scores)
    values = [scores[name]["average_precision"]["mean"] for name in names]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.barh([name.replace("_", " ") for name in names], values,
                   color=["#9299a1" if name == "majority_baseline" else
                          "#2c8c74" if name == modeling["selected_model"] else "#4472a6"
                          for name in names])
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_xlim(0, max(values) * 1.25)
    ax.set_xlabel("Average precision (higher is better)")
    ax.set_title("Development data: 3-fold cross-validation")
    fig.tight_layout()
    fig.savefig(output / "model_comparison.png", dpi=160)
    plt.close(fig)

    precision, recall, _ = curve
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(recall, precision, color="#2c8c74", linewidth=2,
            label=f"Selected model (AP {evaluation['holdout_metrics']['average_precision']:.3f})")
    ax.axhline(evaluation["holdout_positive_rate"], color="#9299a1", linestyle="--",
               label=f"Positive rate ({evaluation['holdout_positive_rate']:.3f})")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1),
           title="Untouched hold-out: precision–recall trade-off")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(output / "precision_recall_curve.png", dpi=160)
    plt.close(fig)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--sample", type=int, default=0,
                        help="Stratified maximum rows; 0 uses the complete dataset")
    args = parser.parse_args()
    if args.sample < 0 or (args.sample != 0 and args.sample < 1000):
        parser.error("--sample must be 0 or at least 1000")
    result = run(args.data, args.output, args.sample)
    print(json.dumps({"selected_model": result["handoffs"][2]["selected_model"],
                      "holdout_metrics": result["handoffs"][3]["holdout_metrics"]}, indent=2))


if __name__ == "__main__":
    main()
