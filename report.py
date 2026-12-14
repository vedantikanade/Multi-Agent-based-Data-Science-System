"""Render the verified run JSON into a readable report."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def render(result: dict) -> str:
    audit, review, modeling, critic = result["handoffs"]
    scores = modeling["cross_validation"]["scores"]
    metrics = critic["holdout_metrics"]
    matrix = critic["confusion_matrix"]["values"]
    lines = [
        "# Heart survey classification: verified run",
        "",
        "## Question and provenance",
        "",
        "Can seven concurrent survey fields distinguish respondents who reported having had a heart attack? "
        "This is retrospective classification, not future risk prediction.",
        "",
        f"Source: {result['source']} (`{result['data_file']}`).",
        f"File SHA-256: `{result['data_sha256']}`.",
        f"Rows: {audit['raw_rows']:,}; Yes: {audit['target_counts']['Yes']:,}; "
        f"No: {audit['target_counts']['No']:,}; exact full-row duplicates: "
        f"{audit['exact_full_row_duplicates']} (removed before splitting).",
        f"Analysis rows: {audit['analysis_rows']:,}.",
        f"Selected inputs: {', '.join(review['selected'])}.",
        f"Missing entries in selected inputs and target: "
        f"{sum(audit['missing_by_selected_column'].values())}.",
        "",
        "## Evaluation design",
        "",
        f"Stratified 80/20 split, seed {modeling['split']['seed']}: "
        f"{modeling['split']['development_rows']:,} development and "
        f"{modeling['split']['holdout_rows']:,} hold-out rows. "
        f"Positive prevalence: {modeling['split']['holdout_positive_rate']:.2%} in hold-out.",
        "Three-fold stratified cross-validation used development rows only. "
        "Imputation, scaling, and encoding were fitted inside every model pipeline. "
        f"The winner was selected by development {modeling['cross_validation']['selection_metric'].replace('_', ' ')}.",
        "",
        "## Development comparison (cross-validation mean)",
        "",
        "| Model | Average precision | ROC AUC | Accuracy | Recall | Precision | Balanced accuracy |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, values in scores.items():
        lines.append("| " + name.replace("_", " ") + " | " + " | ".join(
            f"{values[key]['mean']:.3f}" for key in
            ["average_precision", "roc_auc", "accuracy", "recall", "precision", "balanced_accuracy"]
        ) + " |")
    lines += [
        "",
        f"Selected model: **{modeling['selected_model'].replace('_', ' ')}**. "
        "The majority baseline has zero recall, showing why its high accuracy is not sufficient.",
        "",
        "## Final hold-out (excluded from model selection)",
        "",
        ", ".join(f"{k.replace('_', ' ')}: **{v:.3f}**" for k, v in metrics.items()) + ".",
        f"Confusion matrix, actual No/Yes by predicted No/Yes: "
        f"[[{matrix[0][0]:,}, {matrix[0][1]:,}], "
        f"[{matrix[1][0]:,}, {matrix[1][1]:,}]].",
        "The selected model catches many respondents who report a prior heart attack, "
        "but many positive predictions are false positives. A positive prediction is not a diagnosis.",
        "",
        "## Agent decisions and limits",
        "",
        "The data auditor, feature reviewer, modeler, and evaluation critic all returned `go`. "
        "The critic checked disjoint row indices, the feature allowlist, pipeline-contained preprocessing, "
        "development-only selection, and one hold-out scoring step.",
        *[f"- {c}" for c in result["caveats"]],
        "- No respondent identifier is present, so person-level independence cannot be verified.",
        "- One random hold-out does not measure performance in another population or year.",
        "- The program was rerun during implementation to fix code and duplicate handling; no model or hyperparameter choice was made from hold-out scores.",
        "",
        "## Figures",
        "",
        "![Source class balance](class_balance.png)",
        "![Development model comparison](model_comparison.png)",
        "![Hold-out precision–recall curve](precision_recall_curve.png)",
        "![Hold-out confusion matrix](confusion_matrix.png)",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    output = ROOT / "artifacts"
    result = json.loads((output / "results.json").read_text(encoding="utf-8"))
    (output / "report.md").write_text(render(result), encoding="utf-8")
    print("Wrote artifacts/report.md")


if __name__ == "__main__":
    main()
