# Credit Card Fraud Detection Pipeline

Este proyecto implementa un pipeline de Machine Learning para detectar transacciones fraudulentas en tarjetas de crédito.  
Se utiliza el dataset público de Kaggle **mlg-ulb/creditcardfraud**, altamente desbalanceado, lo que lo convierte en un reto real de clasificación.

---

## 📂 Estructura del proyecto

credit-card-fraud-detection/
│
├── data/                  # Dataset (creditcard.csv)
├── notebooks/             # Jupyter notebooks
├── src/                   # Código fuente modular
├── models/                # Modelos entrenados exportados (.pkl)
├── requirements.txt       # Librerías necesarias
├── README.md              # Documentación
└── .gitignore             # Archivos ignorados en GitHub

Código

---

## ⚙️ Instalación

1. Clonar el repositorio:
   ```bash
   git clone https://github.com/usuario/credit-card-fraud-detection.git
   cd credit-card-fraud-detection
Instalar dependencias:

bash
pip install -r requirements.txt
Abrir el notebook:

bash
jupyter notebook notebooks/fraud_detection_pipeline.ipynb
📥 Descarga del dataset
El dataset se descarga automáticamente con la librería kagglehub:

python
import kagglehub
path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
El archivo creditcard.csv se copia a la carpeta data/ para mantener la estructura del proyecto.

🔄 Pipeline
El pipeline incluye:

Escalado de variables con StandardScaler

Balanceo de clases con SMOTE

Modelo de clasificación con LogisticRegression

Optimización de hiperparámetros con GridSearchCV

📊 Evaluación
Dado que el dataset está desbalanceado, se utilizan métricas como:

Precision

Recall

F1-score

Matriz de confusión

Ejemplo de visualización:

python
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicción")
plt.ylabel("Real")
plt.show()
💾 Exportación del modelo
El pipeline entrenado se guarda en la carpeta models/:

python
import joblib
joblib.dump(grid.best_estimator_, "models/fraud_pipeline.pkl")
📜 Licencia y créditos
Licencia: MIT

Dataset: Credit Card Fraud Detection - Kaggle (kaggle.com)

