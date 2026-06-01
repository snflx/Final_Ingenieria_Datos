# Tutorial del Proyecto: Pipeline de Ingeniería de Datos y Machine Learning de Ventas

Este tutorial proporciona una explicación detallada paso a paso sobre el diseño, arquitectura y ejecución de nuestro pipeline de procesamiento de ventas e inteligencia artificial.

---

## 🚀 Arquitectura General del Flujo

El flujo de datos de este proyecto sigue la arquitectura moderna de una plataforma de datos híbrida (Lakehouse local):

```
┌─────────────────┐       ┌─────────────────┐       ┌─────────────────┐
│  Datos CSV      │ ───>  │  Procesamiento  │ ───>  │  Almacenamiento │
│  (datos_ventas) │       │    PySpark      │       │     Parquet     │
└─────────────────┘       └─────────────────┘       └─────────────────┘
                                                             │
                                                             ▼
┌─────────────────┐       ┌─────────────────┐       ┌─────────────────┐
│ Predicción ML   │ <───  │ Pipeline Scikit │ <───  │    Streamlit    │
│ (Random Forest) │       │   Learn (PKL)   │       │   Visual App    │
└─────────────────┘       └─────────────────┘       └─────────────────┘
```

---

## 📂 Paso 1: Generación de Datos Dummy Enriquecidos
Para poder aplicar modelos de Inteligencia Artificial y crear tableros visuales interactivos enriquecidos, expandimos la pequeña tabla inicial de 3 registros a un dataset robusto de **1,000 transacciones** usando Python (`generate_data.py`).

### Reglas de Negocio Aplicadas:
1. **Conservación de Datos Iniciales**: Los primeros 3 registros corresponden exactamente a las transacciones solicitadas por la empresa:
   - ID 1: Laptop, cantidad 2, precio 2500
   - ID 2: Mouse, cantidad 5, precio 50
   - ID 3: Teclado, cantidad 3, precio 120
2. **Ampliación Temporal**: Se generaron ventas diarias a lo largo de un período de 6 meses (de diciembre de 2025 a mayo de 2026), lo que permite al modelo de Machine Learning aprender patrones temporales (mes del año, día de la semana).
3. **Segmentación Geográfica y Categorías**: Agregamos dimensiones de Región (`Norte`, `Sur`, `Este`, `Oeste`) y Categorías de Producto (`Equipos`, `Periféricos`, `Accesorios`) para segmentar los datos en el tablero.

---

## ⚙️ Paso 2: Procesamiento de Datos Distribuido con PySpark
El script `process_sales.py` utiliza **Apache Spark** para procesar los datos de manera distribuida. Esto es idóneo para escalar a millones de filas diarias.

### Secuencia del Pipeline en PySpark:
1. **Inicialización**: Se crea una `SparkSession` local optimizada.
2. **Carga Estructurada**: Se lee el archivo CSV, infiriendo de forma automática los tipos de datos (esquema) y respetando las cabeceras:
   ```python
   df = spark.read.csv("data/datos_ventas.csv", header=True, inferSchema=True)
   ```
3. **Cálculo Derivado**: Se calcula de forma paralela la columna `total_venta` multiplicando `cantidad` por `precio`:
   ```python
   df_processed = df.withColumn("total_venta", col("cantidad") * col("precio"))
   ```
4. **Persistencia Optimizada**: Guarda los datos procesados en formato **Parquet** (`data/procesado/`). Parquet es un formato de almacenamiento en columnas altamente comprimido y de alta velocidad de lectura, ideal para analítica de datos.

---

## 🔮 Paso 3: Modelado Predictive de Machine Learning (Random Forest)
Para estimar la demanda futura y optimizar inventarios, entrenamos un modelo de Inteligencia Artificial en el cuaderno Jupyter `ml_model.ipynb` y lo exportamos a producción.

### Detalles de la Inteligencia Artificial:
- **Algoritmo**: `RandomForestRegressor` (Ensamble de Árboles de Decisión). Destaca por su alta estabilidad y capacidad para aprender interacciones complejas de variables categóricas sin sobreajustar.
- **Flujo de Ingeniería de Atributos**:
  - Extraemos el **Mes** (1-12) y el **Día de la Semana** (0-6) a partir de la fecha de venta.
  - Diseñamos un `Pipeline` con un `ColumnTransformer` que automatiza la codificación One-Hot de las variables de texto (`producto`, `region`) y escala/pasa las numéricas (`precio`, `mes`, `dia_semana`).
  ```python
  preprocessor = ColumnTransformer(transformers=[
      ('cat', OneHotEncoder(handle_unknown='ignore'), ['producto', 'region']),
      ('num', 'passthrough', ['precio', 'mes', 'dia_semana'])
  ])
  ```
- **Serialización**: El pipeline completo de preprocesamiento + modelo se guarda en `models/modelo_ventas.pkl` usando `pickle`, lo que garantiza que las predicciones en Streamlit sigan exactamente las mismas transformaciones sin escribir código extra.

---

## 📊 Paso 4: Visualización Interactiva en Streamlit
La aplicación `app.py` unifica todo el ecosistema de datos en una interfaz gráfica premium y amigable para el usuario:
- **Sección Dashboard**: Gráficos interactivos de Plotly que muestran la evolución semanal de las ventas, la cuota de mercado por producto y la segmentación regional.
- **Sección de Pipeline**: Permite disparar el script de Spark con un botón en vivo. **Incluye un fallback automático a Pandas/PyArrow** por si el equipo local no cuenta con la infraestructura Java (JRE/Hadoop) necesaria para Spark, manteniendo la aplicación 100% funcional.
- **Sección de Machine Learning**: Un simulador donde introduces un producto, región, precio y fecha, y el modelo de IA estima instantáneamente la demanda y los ingresos potenciales del día.

---

## 🛠️ Paso 5: Cómo Ejecutar el Proyecto en Local

### 1. Requisitos Previos:
- Python 3.8 o superior instalado.
- (Opcional) Java JDK 11 o superior instalado si se desea ejecutar el procesamiento Spark nativo.

### 2. Preparar el Entorno y Dependencias:
Abre tu consola de comandos en la carpeta del proyecto y ejecuta:
```bash
# 1. Crear entorno virtual
python -m venv .venv

# 2. Activar entorno virtual
# En Windows (PowerShell):
.venv\Scripts\Activate.ps1
# En Windows (CMD):
.venv\Scripts\activate.bat

# 3. Instalar librerías
pip install -r requirements.txt
```

### 3. Generar Datos e Iniciar App:
```bash
# Generar los datos de ventas dummy
python generate_data.py

# Iniciar la aplicación Streamlit
streamlit run app.py
```
La aplicación web se abrirá automáticamente en tu navegador web en la dirección `http://localhost:8501`.
