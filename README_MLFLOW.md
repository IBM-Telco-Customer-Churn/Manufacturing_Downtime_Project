# MLflow tracking for the manufacturing downtime project

This bundle runs the same five classifiers and preprocessing used in the project's `downtime_flag_five_classifiers_filled` notebook: 12 sensor features, median imputation, standard scaling, a stratified 75/25 split, and random state 42. It excludes identifiers, dates, and the text `downtime` field from model inputs.

## Run it

From the project folder, install dependencies and launch the comparison:

```powershell
py -m pip install -r "C:\path\to\outputs\requirements-mlflow.txt"
py "C:\path\to\outputs\track_models.py" --data "manufacturing_cleaned_filled.csv"
```

The command creates `mlflow.db` and `mlflow_artifacts/` in the current folder. The artifact folder contains a CSV, PNG chart, and self-contained HTML comparison report. Each classifier gets its own MLflow run with parameters, accuracy and per-class precision/recall/F1, a confusion matrix, and the fitted sklearn pipeline. A `comparison-report` run stores the cross-model artifacts.

Open the report directly in a browser, or start MLflow's run browser:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then visit `http://127.0.0.1:5000`.

Use `--tracking-uri` to point at a different MLflow tracking store, `--experiment` to name the experiment, and `--output-dir` to select where comparison files are written. Run from the project directory so the database and artifact folder stay with the project. SQLite is used by default because MLflow's local filesystem backend is deprecated.

Class 1 is a machine failure. For operational use, compare failure recall (missed failures) alongside failure precision (false alarms); the highest accuracy alone may not be the best choice.
