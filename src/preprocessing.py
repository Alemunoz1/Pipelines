import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_data(path: str):
    """Carga el dataset desde un archivo CSV."""
    return pd.read_csv(path)

def split_data(df, target="Class", test_size=0.2, random_state=42):
    """Divide el dataset en entrenamiento y prueba."""
    X = df.drop(target, axis=1)
    y = df[target]
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

def scale_data(X_train, X_test):
    """Escala los datos con StandardScaler."""
    scaler = StandardScaler()
    return scaler.fit_transform(X_train), scaler.transform(X_test)
