from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

def evaluate_model(model, X_test, y_test):
    """Imprime métricas de desempeño del modelo."""
    y_pred = model.predict(X_test)
    print("Reporte de clasificación:\n", classification_report(y_test, y_pred))
    print("Matriz de confusión:\n", confusion_matrix(y_test, y_pred))

def evaluate_auc(model, X_test, y_test):
    """Calcula y devuelve el AUC del modelo."""
    y_scores = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_scores)
    print("ROC AUC:", auc)
    return auc
