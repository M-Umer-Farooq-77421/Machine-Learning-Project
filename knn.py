"""KNN: original model and hyperparameter settings."""
from sklearn.neighbors import KNeighborsClassifier
from shared_workflow import run_model

SEED = 42

def run():
    estimator, parameters = (KNeighborsClassifier(),{'model__n_neighbors':[5,15,31,51,81],'model__weights':['uniform','distance']})
    run_model('KNN', estimator, parameters, 'outputs_knn')

if __name__ == "__main__":
    run()
