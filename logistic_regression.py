"""Logistic regression: original model and hyperparameter settings."""
from sklearn.linear_model import LogisticRegression
from shared_workflow import run_model

SEED = 42

def run():
    estimator, parameters = (LogisticRegression(max_iter=5000),{'model__C':[.001,.01,.1,1,10],'model__class_weight':[None,'balanced']})
    run_model('Logistic regression', estimator, parameters, 'outputs_logistic_regression')

if __name__ == "__main__":
    run()
