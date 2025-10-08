# -*- coding: utf-8 -*-
"""Pruebas rápidas contra la API en http://localhost:5000/predict"""
import requests

URL = "http://localhost:5000/predict"

examples = [
    {"features": [5.1, 3.5, 1.4, 0.2]},
    {"features": [6.0, 2.2, 4.0, 1.0]},
    {"features": [6.9, 3.1, 5.4, 2.1]},
]

for i, ex in enumerate(examples, start=1):
    r = requests.post(URL, json=ex, timeout=10)
    print(f"Caso {i}: status={r.status_code}, respuesta={r.text}")

bad_payloads = [
    {},
    {"features": [1, 2, 3]},
    {"features": ["a", 2, 3, 4]},
]

print("\n--- Pruebas de errores ---")
for i, ex in enumerate(bad_payloads, start=1):
    r = requests.post(URL, json=ex, timeout=10)
    print(f"Error {i}: status={r.status_code}, respuesta={r.text}")
