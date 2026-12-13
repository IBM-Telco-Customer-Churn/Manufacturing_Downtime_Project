# Machine Fault Detection — Manufacturing Downtime Prediction

End-to-end **Data Science** capstone project developed for the **Digital Egypt Pioneers Initiative (DEPI)**. The project predicts industrial machine downtime risk (`downtime_flag`) from **12 sensor readings**, compares five classification models with **MLflow** experiment tracking, and serves interactive inference through **Streamlit**.

## Team Members (DEPI Data Science Track)

- **Ahmed Ali**
- **Mohammed Gamal**
- **Basma Tarek**
- **Kyrillos Adel**
- **Mohamed Sarhan**
- **Mohammed Elsawaf**

## Project Structure

```text
Final Project/
├── dashboard/          # Dashboard assets and generated MLflow comparison artifacts (CSV, PNG, HTML)
├── data/               # Raw and processed datasets (including data/processed/manufacturing_cleaned_filled.csv)
├── notebooks/          # Exploratory data analysis, preprocessing, and modeling notebooks
├── src/                # Application and experiment tracking source scripts
│   ├── app.py          # Interactive Streamlit app (single prediction, batch CSV scoring, KNN evaluation)
│   └── track_models.py # Trains 5 classifiers, logs MLflow runs, and exports comparison reports
├── README.md
├── .gitignore
└── requirements.txt
```

## Run Commands & Workflow

### 1. Install Dependencies
Install all required Python libraries from `requirements.txt`:

```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit Fault Detection App
Start the interactive web interface for single-machine sensor prediction, batch CSV scoring, and `75/25` stratified KNN holdout metrics (`accuracy`, `failure recall`, `failure precision`, and `failure F1`):

```bash
streamlit run src/app.py
```

### 3. Train Five Classifiers & Log to MLflow
Train `Decision Tree`, `Random Forest`, `KNN`, `Logistic Regression`, and `SVM` using a pipeline with **median imputation** and **standard scaling** (`random_state=42`, `75/25` stratified split), log parameters, metrics, confusion matrices, and models to MLflow (`sqlite:///mlflow.db`), and generate comparison reports inside `dashboard/mlflow_artifacts/`:

```bash
python3 src/track_models.py
```

### 4. Launch the MLflow Tracking UI
Open the MLflow web interface connected to the project's SQLite tracking database to compare runs, metrics, and artifacts:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Dataset Schema

- **Features (12):** `hydraulic_pressure`, `coolant_pressure`, `air_system_pressure`, `coolant_temperature`, `hydraulic_oil_temperature`, `spindle_bearing_temperature`, `spindle_vibration`, `tool_vibration`, `spindle_speed`, `voltage`, `torque`, `cutting`.
- **Target:** `downtime_flag` (`0` = normal operation, `1` = machine failure).