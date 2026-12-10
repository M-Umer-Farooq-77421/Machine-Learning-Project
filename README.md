# PowerCo project
Open this extracted folder in VS Code. Python 3.11 or 3.12 recommended.

Install: `python -m pip install -r requirements.txt`

EDA only: `python -m streamlit run app.py`

Original ML workflow separately: `python main.py` (may take a long time). Results saved in powerco_updated_outputs. Original Colab notebook included unchanged. SHAP is skipped if calibrated SVM wins because the original SHAP code assumes a pipeline; permutation importance remains available. Plots are saved rather than displayed in main.py.
