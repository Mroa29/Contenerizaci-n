# -*- coding: utf-8 -*-
"""Entrena un modelo sencillo (RandomForest) con el dataset Iris y lo guarda en model.pkl.

Uso:
    python train_model.py
Genera:
    model.pkl  -> contiene el clasificador y metadatos útiles
"""

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from joblib import dump
import os

def main():
    # 1) Cargar datos
    iris = load_iris()
    X, y = iris.data, iris.target
    feature_names = iris.feature_names
    class_names = iris.target_names.tolist()

    # 2) Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # 3) Modelo
    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_train, y_train)

    # 4) Evaluación rápida
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy test: {acc:.3f}\n")
    print("Reporte de clasificación:\n", classification_report(y_test, y_pred, target_names=class_names))

    # 5) Guardar modelo + metadatos
    bundle = {
        "model": clf,
        "feature_count": X.shape[1],
        "feature_names": feature_names,
        "class_names": class_names,
        "dataset": "iris",
    }
    out_path = os.path.join(os.path.dirname(__file__), "model.pkl")
    dump(bundle, out_path)
    print(f"\nModelo guardado en: {out_path}")

if __name__ == "__main__":
    main()
