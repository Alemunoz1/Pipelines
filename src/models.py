from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

def train_logistic_regression(X_train, y_train, balanced=False):
    """Entrena un modelo de regresión logística."""
    if balanced:
        model = LogisticRegression(max_iter=5000, class_weight="balanced", random_state=42)
    else:
        model = LogisticRegression(max_iter=5000, random_state=42)
    model.fit(X_train, y_train)
    return model

def train_random_forest(X_train, y_train):
    """Entrena un modelo Random Forest."""
    model = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42
    )
    model.fit(X_train, y_train)
    return model
