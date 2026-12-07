Manufacturing Downtime — Cleaning and EDA

Dataset: https://www.kaggle.com/datasets/srinivasanusuri/optimization-of-machine-downtime
Included raw file: Machine Downtime.csv (downloaded from this dataset).

1. Keep the files together in one folder.
2. Open Manufacturing_Downtime_Data_Cleaning.ipynb and run cells in order.
3. Open Manufacturing_Downtime_EDA.ipynb and run cells in order.

Libraries: pandas, matplotlib, seaborn. Install in your notebook environment if needed.
The notebooks include executed tables and charts; they can also be rerun.

manufacturing_cleaned_filled.csv: EDA / SQL / dashboard.
manufacturing_cleaned.csv: cleaned but not imputed; split before fitting imputation/scaling.
The original Downtime text label is retained; downtime_flag is the equivalent 0/1 label.
Never include either target column among model inputs.

The two flagged negative sensor readings are treated as missing under a documented
nonnegative-measurement assumption. Other extreme readings are not automatically removed.
Displayed tables use two decimal places; source/saved measurements retain precision.

The failure label does not document a future prediction horizon or downtime duration.
Do not claim advance warning or measured cost savings without additional evidence.
