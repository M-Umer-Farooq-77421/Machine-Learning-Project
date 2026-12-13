"""Decision tree: original model and hyperparameter settings."""
from sklearn.tree import DecisionTreeClassifier
from shared_workflow import run_model

SEED = 42

def run():
    estimator, parameters = (DecisionTreeClassifier(random_state=SEED),{'model__max_depth':[3,6,10,15,None],'model__min_samples_leaf':[5,15,30,50],'model__class_weight':[None,'balanced']})
    run_model('Decision tree', estimator, parameters, 'outputs_decision_tree')

if __name__ == "__main__":
    run()
