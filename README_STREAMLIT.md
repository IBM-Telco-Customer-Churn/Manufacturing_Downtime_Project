# Machine Fault Detection — Streamlit

Interactive Streamlit deployment page for the manufacturing downtime project using K-Nearest Neighbors (KNN).

## Run in an isolated environment (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-streamlit.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

A virtual environment avoids conflicts with packages installed for other projects. The requirements include Starlette 0.46 or newer because Streamlit's gzip middleware imports a symbol added there.

Keep `manufacturing_cleaned_filled.csv` beside `app.py`, or upload a labeled training CSV in the sidebar. The page expects the project's 12 sensor columns plus `downtime_flag`. Batch scoring accepts the 12 feature columns and produces a downloadable CSV with fault labels and probabilities.

## Model

Median imputation → standard scaling → default `KNeighborsClassifier`. Holdout evaluation follows the project setup: stratified 75/25 split and random state 42. For deployment, the final pipeline is refit on all labeled rows. Class 1 indicates a machine failure.
