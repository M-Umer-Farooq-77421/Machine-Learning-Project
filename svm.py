"""SVM: original model and hyperparameter settings."""
from sklearn.svm import SVC
from shared_workflow import run_model

SEED = 42

def run():
    estimator, parameters = (SVC(kernel='rbf',probability=False,random_state=SEED,cache_size=300),{'model__C':[.3,1,3],'model__gamma':['scale',.01],'model__class_weight':[None,'balanced']})
    run_model('SVM', estimator, parameters, 'outputs_svm')

if __name__ == "__main__":
    run()
