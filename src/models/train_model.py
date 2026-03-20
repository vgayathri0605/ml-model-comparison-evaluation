from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

def train_models(X_train, y_train):
    models = {}

    # Logistic Regression
    lr = LogisticRegression()
    lr.fit(X_train, y_train)
    models["logistic_regression"] = lr

    # Random Forest
    rf = RandomForestClassifier()
    rf.fit(X_train, y_train)
    models["random_forest"] = rf

    return models