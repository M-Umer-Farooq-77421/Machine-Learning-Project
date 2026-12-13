# PowerCo – separate model scripts

Install: 'python -m pip install -r requirements.txt'

Run independently from this folder:

'python logistic_regression.py'
'python knn.py'
'python decision_tree.py
'python svm.py'
'python -m streamlit run app.py' (EDA only)

Each model script retains the original preprocessing, split, hyperparameter search, client-only and combined feature experiments, validation threshold tuning and evaluation. Each writes its own outputs directory and ZIP. Selection is within that algorithm, not across all four. Compare the four cv_comparison.csv files to select the overall winner by CV AP. SVM skips SHAP as in the original local script. Original Colab notebook is retained for reference. Syntax checked; full training not rerun.


## Shared workflow version
All original per-model operations are retained in shared_workflow.py; each model file defines its own original estimator and search parameters. No training or evaluation steps were intentionally removed. Plot colors are explicit for compatibility. Each model still produces its own outputs and ZIP. Run using Python 3.12 on Windows, e.g. 'py -3.12 knn.py', or 'py -3.12 main.py' to execute all four independently in sequence. The runner stops if any script fails. Dashboard: 'py -3.12 -m streamlit run app.py'.
