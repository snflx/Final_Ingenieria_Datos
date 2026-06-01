# 📊 Sales Data Pipeline & Predictive Analytics Engine

Un sistema completo de ingeniería de datos y analítica predictiva. Este proyecto implementa una solución de Big Data para cargar, transformar y analizar información de ventas corporativas utilizando **PySpark**, **Parquet**, **Machine Learning (Random Forest)** y **Streamlit**.

---

## 🚀 Características del Proyecto

1. **Ingestión e Ingeniería de Datos (PySpark)**:
   - Carga automatizada del archivo de ventas CSV diario.
   - Cálculo escalable de la columna derivada `total_venta` (`cantidad * precio`) mediante Apache Spark.
   - Almacenamiento optimizado de salida en formato en columnas **Parquet** (comprimido con Snappy para consultas ultra rápidas).
2. **Tablero de Análisis Interactivo (Streamlit)**:
   - Dashboard dinámico para el monitoreo de indicadores clave de rendimiento (KPIs) de ventas, como ingresos totales, ticket promedio e ingresos semanales.
   - Panel interactivo para disparar y visualizar el estado del pipeline de PySpark, incluyendo un fallback automático a Pandas/PyArrow en caso de ausencia de entorno de Java.
3. **Machine Learning Integrado (Random Forest Regressor)**:
   - Modelo predictivo moderno entrenado para simular la demanda y el volumen de stock necesario para cada producto en función de la estacionalidad (mes, día de la semana) y la geografía (región).
   - Visualización integrada en la aplicación web para explicar la importancia de cada variable en las decisiones del modelo (Explicabilidad de IA).
4. **Documentación Premium e Interactiva**:
   - `index.html`: Una landing page estéticamente impresionante con diseño glassmorphism modo oscuro para presentar el proyecto.
   - `tutorial.md`: Un tutorial técnico exhaustivo explicando paso a paso la arquitectura del pipeline.
   - `ml_model.ipynb`: Un cuaderno Jupyter con el flujo completo de análisis de datos y entrenamiento del modelo.

---

## 📂 Estructura de Archivos

```text
Final Ingenieria De Datos/
├── data/
│   ├── datos_ventas.csv         # Archivo de ventas diario (incluye datos dummy y registros base)
│   └── procesado/               # Dataset de salida procesado en formato Parquet
├── models/
│   └── modelo_ventas.pkl        # Modelo RandomForest entrenado serializado
├── process_sales.py             # Pipeline de procesamiento Big Data en PySpark
├── train_model.py               # Entrenamiento del modelo RandomForest y cálculo de métricas
├── generate_data.py             # Generador de datos dummy enriquecidos y estacionales
├── app.py                       # Interfaz interactiva de Streamlit (Visualización y Predicción)
├── ml_model.ipynb               # Cuaderno Jupyter interactivo de modelado de ML
├── index.html                   # Landing page de presentación interactiva (Premium UI)
├── tutorial.md                  # Explicación paso a paso de la arquitectura
├── README.md                    # Documentación principal
└── requirements.txt             # Dependencias de Python del proyecto
```

---

## 🛠️ Instrucciones de Ejecución

### Paso 1: Clonar y Acceder al Directorio
Abre la terminal en la carpeta del proyecto:
```bash
cd "c:\Users\Juan\Desktop\Final Ingenieria De Datos"
```

### Paso 2: Crear e Instalar Dependencias
Se recomienda utilizar un entorno virtual de Python:
```bash
# Crear entorno virtual
python -m venv .venv

# Activar entorno virtual (Windows)
.venv\Scripts\activate

# Instalar librerías
pip install -r requirements.txt
```

### Paso 3: Generar los Datos Dummy
```bash
python generate_data.py
```

### Paso 4: Ejecutar el Pipeline de PySpark
```bash
python process_sales.py
```

### Paso 5: Entrenar el Modelo de Machine Learning
```bash
python train_model.py
```

### Paso 6: Lanzar la Aplicación Streamlit
```bash
streamlit run app.py
```
La aplicación web interactiva se cargará automáticamente en la dirección: `http://localhost:8501`.

### Paso 7: Ver Presentación Interactiva del Proyecto
Haz doble clic en el archivo [index.html](file:///c:/Users/Juan/Desktop/Final%20Ingenieria%20De%20Datos/index.html) en tu explorador de archivos para abrir la landing page premium explicativa.
