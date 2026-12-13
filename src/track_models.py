"""Train the project's five downtime classifiers and log comparable MLflow runs."""

from __future__ import annotations

import argparse
import base64
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


FEATURES = [
    "hydraulic_pressure", "coolant_pressure", "air_system_pressure",
    "coolant_temperature", "hydraulic_oil_temperature",
    "spindle_bearing_temperature", "spindle_vibration", "tool_vibration",
    "spindle_speed", "voltage", "torque", "cutting",
]
TARGET = "downtime_flag"
RANDOM_STATE = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "manufacturing_cleaned_filled.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "dashboard" / "mlflow_artifacts"
DEFAULT_TRACKING_URI = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"


def build_pipeline(estimator):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", estimator),
    ])


def comparison_figure(results: pd.DataFrame) -> bytes:
    metrics = ["Accuracy", "Precision_1", "Recall_1", "F1_1"]
    labels = ["Accuracy", "Failure precision", "Failure recall", "Failure F1"]
    colors = ["#2563eb", "#0891b2", "#ea580c", "#7c3aed"]
    fig, ax = plt.subplots(figsize=(11, 5.8))
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#f8fafc")
    x = range(len(results))
    width = 0.19
    for i, (metric, label, color) in enumerate(zip(metrics, labels, colors)):
        bars = ax.bar([v + (i - 1.5) * width for v in x], results[metric], width,
                      label=label, color=color, edgecolor="white", linewidth=0.8)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_ylim(0, 1.14)
    ax.set_ylabel("Score", color="#334155")
    ax.set_xticks(list(x), results.index, rotation=12, ha="right")
    ax.set_title("Downtime classifier comparison", loc="left", fontsize=17,
                 fontweight="bold", color="#0f172a", pad=18)
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=170, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buffer.getvalue()


def write_report(results: pd.DataFrame, chart: bytes, output_dir: Path, test_rows: int) -> None:
    results.to_csv(output_dir / "model_comparison.csv", float_format="%.4f")
    (output_dir / "model_comparison.png").write_bytes(chart)
    table = results[["Accuracy", "Precision_1", "Recall_1", "F1_1"]].rename(columns={
        "Precision_1": "Failure precision", "Recall_1": "Failure recall", "F1_1": "Failure F1",
    }).to_html(float_format=lambda x: f"{x:.3f}", classes="scores", border=0)
    encoded = base64.b64encode(chart).decode("ascii")
    winner = results["F1_1"].idxmax()
    html = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Downtime model comparison</title><style>
body{{margin:0;background:#f1f5f9;color:#0f172a;font:15px/1.55 system-ui,Segoe UI,sans-serif}}
main{{max-width:1050px;margin:40px auto;padding:0 20px}}.card{{background:#fff;border:1px solid #e2e8f0;border-radius:16px;padding:24px;margin:18px 0;box-shadow:0 6px 24px #0f172a0a}}
h1{{font-size:28px;margin:0}}.sub{{color:#64748b;margin-top:5px}}.winner{{display:inline-block;background:#ecfdf5;color:#047857;padding:7px 12px;border-radius:99px;font-weight:650;margin-top:15px}}
img{{width:100%;height:auto}}table{{width:100%;border-collapse:collapse;text-align:right}}th,td{{padding:12px 10px;border-bottom:1px solid #e2e8f0}}th{{color:#475569;font-size:13px}}th:first-child,td:first-child{{text-align:left}}tbody tr:last-child td{{border:0}}
.note{{color:#64748b;font-size:13px}}code{{background:#f1f5f9;padding:2px 5px;border-radius:4px}}</style><main>
<section class="card"><h1>Downtime model comparison</h1><div class="sub">Five classifiers · shared stratified 75/25 split · {test_rows:,} test records</div><div class="winner">Best failure F1: {winner} ({results.loc[winner, 'F1_1']:.3f})</div></section>
<section class="card"><img alt="Grouped bar chart comparing accuracy and failure class metrics" src="data:image/png;base64,{encoded}"></section>
<section class="card"><h2>Scores</h2>{table}<p class="note">Class 1 represents a machine failure. Higher failure recall means fewer failures missed; precision indicates how often failure alerts are correct. Models use default settings from the project notebook.</p></section></main></html>'''
    (output_dir / "model_comparison.html").write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH,
                        help="Path to manufacturing_cleaned_filled.csv")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)
    parser.add_argument("--experiment", default="manufacturing-downtime-classifiers")
    args = parser.parse_args()
    data_path = args.data.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path, parse_dates=["date"])
    X, y = df[FEATURES].copy(), df[TARGET].copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )
    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        "KNN": KNeighborsClassifier(),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "SVM": SVC(random_state=RANDOM_STATE),
    }

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment)
    records = []
    for name, estimator in models.items():
        pipeline = build_pipeline(estimator)
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        precision, recall, f1, support = precision_recall_fscore_support(
            y_test, pred, labels=[0, 1], zero_division=0
        )
        row = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision_0": precision[0], "Recall_0": recall[0], "F1_0": f1[0],
            "Support_0": int(support[0]), "Precision_1": precision[1],
            "Recall_1": recall[1], "F1_1": f1[1], "Support_1": int(support[1]),
        }
        records.append(row)
        with mlflow.start_run(run_name=name):
            mlflow.set_tags({"model_name": name, "target": TARGET, "dataset": data_path.name})
            mlflow.log_params({
                "estimator": estimator.__class__.__name__,
                "test_size": 0.25, "random_state": RANDOM_STATE,
                "features": len(FEATURES), "train_rows": len(X_train),
                "test_rows": len(X_test), "imputer": "median", "scaler": "standard",
            })
            mlflow.log_metrics({k.lower(): float(v) for k, v in row.items()
                                if k not in {"Model", "Support_0", "Support_1"}})
            mlflow.log_metrics({"support_class_0": support[0], "support_class_1": support[1]})
            matrix = confusion_matrix(y_test, pred, labels=[0, 1])
            mlflow.log_dict({"labels": [0, 1], "matrix": matrix.tolist()}, "confusion_matrix.json")
            mlflow.sklearn.log_model(
                pipeline,
                name="model",
                serialization_format="pickle",
                pip_requirements=[
                    f"mlflow=={mlflow.__version__}",
                    f"scikit-learn=={sklearn.__version__}",
                    f"pandas=={pd.__version__}",
                ],
            )

    results = pd.DataFrame(records).set_index("Model")
    chart = comparison_figure(results)
    write_report(results, chart, output_dir, len(X_test))
    with mlflow.start_run(run_name="comparison-report"):
        mlflow.set_tag("run_type", "comparison_report")
        mlflow.log_artifact(str(output_dir / "model_comparison.csv"))
        mlflow.log_artifact(str(output_dir / "model_comparison.png"))
        mlflow.log_artifact(str(output_dir / "model_comparison.html"))

    print(results[["Accuracy", "Precision_1", "Recall_1", "F1_1"]].round(3).to_string())
    print(f"\nComparison report: {output_dir / 'model_comparison.html'}")
    print(f"MLflow UI: mlflow ui --backend-store-uri {args.tracking_uri}")


if __name__ == "__main__":
    main()