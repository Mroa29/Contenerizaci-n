# ACTIVIDAD SESIÓN 2 — Contenerización de una API ML con Docker

Crea una **API Flask** que sirve un modelo **Iris** y empaquétala en **Docker**.

## Estructura
```
actividad_sesion_2/
├─ app.py
├─ train_model.py
├─ test_api.py
├─ Dockerfile
├─ requirements.txt
└─ .dockerignore
```
> `model.pkl` se genera al entrenar.

---

## 1) Ejecutar local (validación previa)

```bash
# (opcional) entorno virtual
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt

# Entrenar y serializar
python train_model.py   # genera model.pkl

# Levantar API
python app.py           # http://localhost:5000
```

**Probar**:
```bash
curl -X GET http://localhost:5000/
curl -X POST http://localhost:5000/predict -H "Content-Type: application/json" -d "{"features":[5.1,3.5,1.4,0.2]}"
```

---

## 2) Docker

**Construir imagen**:
```bash
docker build -t ml-api:latest .
```

**Ejecutar contenedor (mapeo puerto 5000)**:
```bash
# Si ya generaste model.pkl localmente y quieres copiarlo en la imagen, reconstruye.
# Alternativa: montar el archivo como volumen:
python train_model.py
docker run --rm -p 5000:5000 -v $(pwd)/model.pkl:/app/model.pkl ml-api:latest
```

**Probar**:
```bash
curl -X GET http://localhost:5000/
curl -X POST http://localhost:5000/predict -H "Content-Type: application/json" -d "{"features":[6.9,3.1,5.4,2.1]}"
```

---

## 3) Entregables (checklist)
- [ ] app.py (con `/` y `/predict`)
- [ ] train_model.py + model.pkl
- [ ] Dockerfile
- [ ] requirements.txt
- [ ] Evidencias: capturas de `docker build`, `docker run`, y pruebas (`curl`/Postman).

---

## 4) Tips
- Si recibes `model.pkl` no encontrado, ejecuta `python train_model.py` y vuelve a correr el contenedor montando el archivo.
- Si el puerto 5000 está ocupado, usa `-p 8000:5000` y prueba en `http://localhost:8000`.
- Cambios en dependencias requieren **reconstruir** la imagen.
