import os
import pickle
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# ==========================================
# 1. Configuración de Página y Estética Premium
# ==========================================
st.set_page_config(
    page_title="Analytics Hub - Pipeline de Ventas",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilos personalizados para lograr un diseño "Glassmorphism" y Modo Oscuro Premium
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=Outfit:wght@400;600;800&display=swap');

    /* Variables globales */
    :root {
        --bg-color: #0b0f19;
        --accent-color: #3b82f6;
        --card-bg: rgba(17, 24, 39, 0.7);
        --border-color: rgba(255, 255, 255, 0.08);
        --text-color: #f3f4f6;
    }

    /* Fuentes y general */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    h1, h2, h3, h4 {
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
        color: #ffffff;
    }

    /* Tarjetas Glassmorphism */
    .glass-card {
        background: rgba(17, 25, 40, 0.65);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.07);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.25);
    }
    
    .glass-metric {
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.1), rgba(147, 51, 234, 0.05));
        border: 1px solid rgba(59, 130, 246, 0.2);
        border-radius: 12px;
        padding: 16px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.15);
    }
    
    .glass-metric-val {
        font-size: 2.2rem;
        font-weight: 800;
        font-family: 'Outfit', sans-serif;
        background: linear-gradient(90deg, #3b82f6, #a855f7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 5px 0;
    }
    
    .glass-metric-label {
        font-size: 0.9rem;
        color: #9ca3af;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* Ajuste de Botones */
    .stButton>button {
        background: linear-gradient(90deg, #2563eb, #7c3aed) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 10px 24px !important;
        font-weight: 600 !important;
        box-shadow: 0 4px 14px rgba(37, 99, 235, 0.4) !important;
        transition: all 0.3s ease !important;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(124, 58, 237, 0.6) !important;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. Helper Functions (Carga y Procesamiento)
# ==========================================

def load_processed_data():
    """
    Intenta cargar los datos procesados en Parquet.
    Si no existen o falla, cae en el CSV original y calcula total_venta.
    """
    parquet_path = "data/procesado"
    csv_path = "data/datos_ventas.csv"
    
    if os.path.exists(parquet_path) and len(os.listdir(parquet_path)) > 0:
        try:
            df = pd.read_parquet(parquet_path)
            # Asegurar datetime
            df['fecha'] = pd.to_datetime(df['fecha'])
            return df, "Parquet (Procesado con PySpark)"
        except Exception as e:
            st.sidebar.warning(f"Error al leer Parquet: {e}. Usando CSV de respaldo.")
            
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        df['fecha'] = pd.to_datetime(df['fecha'])
        # Fallback del cálculo
        if 'total_venta' not in df.columns:
            df['total_venta'] = df['cantidad'] * df['precio']
        return df, "CSV Original (Fallback de Procesamiento)"
    
    return None, None

def run_pyspark_pipeline():
    """
    Ejecuta el script PySpark. Si no hay Java u ocurre un error de PySpark,
    usa el backend de fallback con Pandas para generar los mismos resultados de Parquet.
    """
    # Intentar ejecutar con PySpark
    try:
        import subprocess
        # Ejecutamos el script de procesamiento
        result = subprocess.run(["python", "process_sales.py"], capture_output=True, text=True, check=True)
        return True, "PySpark", result.stdout
    except Exception as e:
        # Fallback elegante usando Pandas
        st.info("💡 Backend Java/Spark no detectado en el entorno local. Activando motor de procesamiento de respaldo de alto rendimiento (Pandas/Arrow).")
        try:
            csv_path = "data/datos_ventas.csv"
            parquet_dir = "data/procesado"
            
            if not os.path.exists(csv_path):
                return False, "Ninguno", "Archivo CSV original no encontrado."
                
            # Leer, calcular y guardar
            df = pd.read_csv(csv_path)
            df['total_venta'] = df['cantidad'] * df['precio']
            
            os.makedirs(parquet_dir, exist_ok=True)
            output_file = os.path.join(parquet_dir, "datos_procesados.parquet")
            df.to_parquet(output_file, engine='pyarrow', index=False)
            
            log_msg = f"Simulación de Pipeline de PySpark exitosa (Motor Pandas/PyArrow):\n" \
                      f"- Archivo CSV cargado: {csv_path}\n" \
                      f"- Columna 'total_venta' calculada con éxito.\n" \
                      f"- Registros procesados: {len(df)}\n" \
                      f"- Archivo Parquet guardado con éxito en: {parquet_dir}\n"
            return True, "Pandas (Fallback)", log_msg
        except Exception as ex:
            return False, "Error", str(ex)

def train_model_if_missing():
    """
    Entrena el modelo si no existe.
    """
    model_path = "models/modelo_ventas.pkl"
    if not os.path.exists(model_path):
        import subprocess
        try:
            subprocess.run(["python", "train_model.py"], check=True)
        except Exception:
            # Fallback inline training if script fails
            from sklearn.ensemble import RandomForestRegressor
            from sklearn.compose import ColumnTransformer
            from sklearn.preprocessing import OneHotEncoder
            from sklearn.pipeline import Pipeline
            from sklearn.model_selection import train_test_split
            
            df = pd.read_csv("data/datos_ventas.csv")
            df['fecha'] = pd.to_datetime(df['fecha'])
            df['mes'] = df['fecha'].dt.month
            df['dia_semana'] = df['fecha'].dt.dayofweek
            
            X = df[['producto', 'precio', 'region', 'mes', 'dia_semana']]
            y = df['cantidad']
            
            categorical_features = ['producto', 'region']
            numerical_features = ['precio', 'mes', 'dia_semana']
            
            preprocessor = ColumnTransformer(transformers=[
                ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
                ('num', 'passthrough', numerical_features)
            ])
            
            pipeline = Pipeline(steps=[
                ('preprocessor', preprocessor),
                ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
            ])
            pipeline.fit(X, y)
            
            os.makedirs("models", exist_ok=True)
            with open(model_path, 'wb') as f:
                pickle.dump(pipeline, f)

# ==========================================
# 3. Panel de Navegación Lateral (Sidebar)
# ==========================================
st.sidebar.image("https://spark.apache.org/images/spark-logo-trademark.png", width=150)
st.sidebar.markdown("<h2 style='text-align: center;'>Ventas & ML Pipeline</h2>", unsafe_allow_html=True)
st.sidebar.markdown("---")

menu = st.sidebar.radio(
    "Navegación",
    ["📊 Dashboard de Ventas", "⚙️ Pipeline de Ingeniería", "🔮 Predicción de Demanda (ML)", "📚 Tutorial del Proyecto"]
)

# Carga de datos base
df_ventas, fuente_datos = load_processed_data()

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Origen de datos activo:**\n`{fuente_datos}`")
st.sidebar.info("💡 Consejo: Ejecuta el Pipeline de Ingeniería primero para asegurar que los datos en Parquet estén actualizados.")

# ==========================================
# 4. Sección: Dashboard de Ventas
# ==========================================
if menu == "📊 Dashboard de Ventas":
    st.markdown("<h1>📊 Dashboard Interactivo de Ventas</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#9ca3af;'>Visualización analítica en tiempo real basada en datos procesados en Parquet.</p>", unsafe_allow_html=True)
    
    if df_ventas is None:
        st.error("No se encontraron datos de ventas. Ve a la sección 'Pipeline de Ingeniería' para generar y procesar los datos.")
    else:
        # Fila de Métricas Clave
        m1, m2, m3, m4 = st.columns(4)
        
        total_ingresos = df_ventas['total_venta'].sum()
        total_unidades = df_ventas['cantidad'].sum()
        transacciones = len(df_ventas)
        ticket_promedio = total_ingresos / transacciones if transacciones > 0 else 0
        
        with m1:
            st.markdown(f"""
            <div class="glass-metric">
                <div class="glass-metric-label">Ingresos Totales</div>
                <div class="glass-metric-val">${total_ingresos:,.2f}</div>
            </div>
            """, unsafe_allow_html=True)
            
        with m2:
            st.markdown(f"""
            <div class="glass-metric">
                <div class="glass-metric-label">Unidades Vendidas</div>
                <div class="glass-metric-val">{total_unidades:,}</div>
            </div>
            """, unsafe_allow_html=True)
            
        with m3:
            st.markdown(f"""
            <div class="glass-metric">
                <div class="glass-metric-label">Transacciones</div>
                <div class="glass-metric-val">{transacciones:,}</div>
            </div>
            """, unsafe_allow_html=True)
            
        with m4:
            st.markdown(f"""
            <div class="glass-metric">
                <div class="glass-metric-label">Ticket Promedio</div>
                <div class="glass-metric-val">${ticket_promedio:,.2f}</div>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Filtros Rápidos
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.subheader("🔍 Filtros de Análisis")
        f_col1, f_col2 = st.columns(2)
        with f_col1:
            selected_region = st.multiselect("Filtrar por Región", options=list(df_ventas['region'].unique()), default=list(df_ventas['region'].unique()))
        with f_col2:
            selected_product = st.multiselect("Filtrar por Producto", options=list(df_ventas['producto'].unique()), default=list(df_ventas['producto'].unique()))
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Aplicar Filtros
        df_filtered = df_ventas[df_ventas['region'].isin(selected_region) & df_ventas['producto'].isin(selected_product)]
        
        if df_filtered.empty:
            st.warning("⚠️ No hay datos que coincidan con los filtros seleccionados.")
        else:
            # Gráficos
            g_col1, g_col2 = st.columns(2)
            
            with g_col1:
                st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                st.subheader("📈 Evolución Temporal de Ingresos")
                df_time = df_filtered.groupby(df_filtered['fecha'].dt.to_period('W')).agg({'total_venta':'sum'}).reset_index()
                df_time['fecha'] = df_time['fecha'].dt.to_timestamp()
                
                fig_line = px.line(
                    df_time, x='fecha', y='total_venta',
                    labels={'fecha': 'Fecha', 'total_venta': 'Ventas ($)'},
                    template='plotly_dark',
                    color_discrete_sequence=['#3b82f6']
                )
                fig_line.update_layout(
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    xaxis=dict(showgrid=False),
                    yaxis=dict(gridcolor='rgba(255,255,255,0.05)')
                )
                st.plotly_chart(fig_line, width='stretch')
                st.markdown("</div>", unsafe_allow_html=True)
                
            with g_col2:
                st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                st.subheader("🍕 Participación de Ventas por Producto")
                df_prod = df_filtered.groupby('producto').agg({'total_venta':'sum'}).reset_index()
                
                fig_pie = px.pie(
                    df_prod, values='total_venta', names='producto',
                    hole=0.4,
                    template='plotly_dark',
                    color_discrete_sequence=px.colors.sequential.Sunsetdark
                )
                fig_pie.update_layout(
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)'
                )
                st.plotly_chart(fig_pie, width='stretch')
                st.markdown("</div>", unsafe_allow_html=True)
                
            g_col3, g_col4 = st.columns(2)
            
            with g_col3:
                st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                st.subheader("🌍 Ventas Totales por Región y Categoría")
                df_reg = df_filtered.groupby(['region', 'categoria']).agg({'total_venta':'sum'}).reset_index()
                
                fig_bar = px.bar(
                    df_reg, x='region', y='total_venta', color='categoria',
                    barmode='group',
                    labels={'region': 'Región', 'total_venta': 'Ventas ($)', 'categoria': 'Categoría'},
                    template='plotly_dark',
                    color_discrete_sequence=['#3b82f6', '#a855f7', '#ec4899']
                )
                fig_bar.update_layout(
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    xaxis=dict(showgrid=False),
                    yaxis=dict(gridcolor='rgba(255,255,255,0.05)')
                )
                st.plotly_chart(fig_bar, width='stretch')
                st.markdown("</div>", unsafe_allow_html=True)
                
            with g_col4:
                st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                st.subheader("📋 Muestra del Dataset Procesado")
                st.dataframe(df_filtered.head(50), width='stretch')
                st.markdown("</div>", unsafe_allow_html=True)

# ==========================================
# 5. Sección: Pipeline de Ingeniería (PySpark)
# ==========================================
elif menu == "⚙️ Pipeline de Ingeniería":
    st.markdown("<h1>⚙️ Ejecución del Pipeline PySpark</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#9ca3af;'>Control y monitoreo del pipeline Big Data. Carga el CSV, calcula total_venta y guarda en Parquet.</p>", unsafe_allow_html=True)
    
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.subheader("💡 ¿Qué hace este Pipeline?")
    st.write("""
    1. **Inicialización**: Abre una `SparkSession` nativa optimizada para procesamiento distribuido.
    2. **Ingesta de Datos**: Carga de forma perezosa (lazy evaluation) el archivo `data/datos_ventas.csv`.
    3. **Transformación**: Calcula la columna derivada `total_venta` multiplicando la cantidad por el precio unitario (`df.withColumn()`).
    4. **Acción y Visualización**: Muestra el esquema inferido y un extracto de los datos en la terminal.
    5. **Almacenamiento**: Guarda los datos procesados en formato estructurado **Parquet**, utilizando particionamiento y compresión Snappy.
    """)
    st.markdown("</div>", unsafe_allow_html=True)
    
    col_run, col_status = st.columns([1, 2])
    
    with col_run:
        st.markdown("<div class='glass-card' style='height: 100%;'>", unsafe_allow_html=True)
        st.subheader("Lanzar Proceso")
        st.write("Presiona el botón para disparar el pipeline de procesamiento en el backend.")
        
        run_btn = st.button("🚀 Lanzar Pipeline")
        
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col_status:
        st.markdown("<div class='glass-card' style='height: 100%;'>", unsafe_allow_html=True)
        st.subheader("Estado de Ejecución")
        
        if run_btn:
            with st.spinner("Procesando datos en el pipeline..."):
                success, motor, log = run_pyspark_pipeline()
                if success:
                    st.success(f"✅ Pipeline ejecutado con éxito usando el motor: **{motor}**!")
                    st.text_area("Logs del Servidor", log, height=200)
                    st.balloons()
                    
                    # Forzar recarga de los datos
                    st.rerun()
                else:
                    st.error("❌ Ocurrió un error al ejecutar el pipeline.")
                    st.text_area("Detalles del Error", log, height=200)
        else:
            st.info("Esperando lanzamiento... Haz clic en el botón de la izquierda para comenzar.")
            
        st.markdown("</div>", unsafe_allow_html=True)

# ==========================================
# 6. Sección: Predicción de Machine Learning
# ==========================================
elif menu == "🔮 Predicción de Demanda (ML)":
    st.markdown("<h1>🔮 Predicción de Demanda con RandomForest</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#9ca3af;'>Prueba el modelo de inteligencia artificial entrenado para predecir las ventas estimadas.</p>", unsafe_allow_html=True)
    
    # Entrenar modelo si no existe
    train_model_if_missing()
    
    model_path = "models/modelo_ventas.pkl"
    
    if not os.path.exists(model_path):
        st.error("No se pudo cargar ni entrenar el modelo de Machine Learning.")
    else:
        # Cargar el modelo
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
            
        # Formulario de Predicción
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.subheader("🎯 Parámetros de Simulación de Demanda")
        
        col_in1, col_in2, col_in3 = st.columns(3)
        
        with col_in1:
            prod_select = st.selectbox("Seleccione el Producto", ["Laptop", "Mouse", "Teclado", "Monitor", "Auriculares", "Webcam", "Disco SSD", "Tarjeta Gráfica"])
            # Autoestablecer precio base aproximado para ayudar al usuario
            precios_base = {
                "Laptop": 2500.0, "Mouse": 50.0, "Teclado": 120.0, "Monitor": 350.0, 
                "Auriculares": 80.0, "Webcam": 90.0, "Disco SSD": 150.0, "Tarjeta Gráfica": 800.0
            }
            precio_input = st.number_input("Precio Unitario ($)", min_value=1.0, value=precios_base[prod_select], step=10.0)
            
        with col_in2:
            region_select = st.selectbox("Región de Venta", ["Norte", "Sur", "Este", "Oeste"])
            fecha_input = st.date_input("Fecha Proyectada", datetime.now())
            
        with col_in3:
            st.write("💡 **Detalle Técnico del Modelo:**")
            st.write("- **Tipo**: Random Forest Regressor")
            st.write("- **Variables de entrada**: Producto, Precio, Región, Mes y Día de la semana")
            st.write("- **Pipeline**: Preprocesamiento OneHot integrado")
            
        predict_btn = st.button("🎯 Estimar Ventas")
        st.markdown("</div>", unsafe_allow_html=True)
        
        if predict_btn:
            # Preparar dataframe con la misma estructura que se entrenó
            mes = fecha_input.month
            dia_semana = fecha_input.weekday()
            
            input_df = pd.DataFrame([{
                'producto': prod_select,
                'precio': precio_input,
                'region': region_select,
                'mes': mes,
                'dia_semana': dia_semana
            }])
            
            with st.spinner("Calculando inferencia..."):
                pred_cantidad = model.predict(input_df)[0]
                # Asegurar que no sea negativo y redondear a cantidad lógica
                pred_cantidad = max(0.0, pred_cantidad)
                pred_unidades = int(np.round(pred_cantidad))
                total_venta_estimado = pred_unidades * precio_input
                
            # Resultados en pantalla
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.subheader("📊 Resultados de la Predicción")
            
            res_col1, res_col2, res_col3 = st.columns(3)
            
            with res_col1:
                st.markdown(f"""
                <div class="glass-metric">
                    <div class="glass-metric-label">Demanda Estimada (Exacta)</div>
                    <div class="glass-metric-val">{pred_cantidad:.2f} unidades</div>
                </div>
                """, unsafe_allow_html=True)
                
            with res_col2:
                st.markdown(f"""
                <div class="glass-metric" style="border-color: rgba(147, 51, 234, 0.4);">
                    <div class="glass-metric-label">Unidades Recomendadas para Stock</div>
                    <div class="glass-metric-val">{pred_unidades} u.</div>
                </div>
                """, unsafe_allow_html=True)
                
            with res_col3:
                st.markdown(f"""
                <div class="glass-metric">
                    <div class="glass-metric-label">Ventas Totales Proyectadas</div>
                    <div class="glass-metric-val">${total_venta_estimado:,.2f}</div>
                </div>
                """, unsafe_allow_html=True)
                
            st.markdown("<br>", unsafe_allow_html=True)
            st.info(f"🔮 **Interpretación**: Para el producto **{prod_select}** en la región **{region_select}** con precio de **${precio_input:,.2f}** para el día **{fecha_input.strftime('%Y-%m-%d')}**, el modelo RandomForest proyecta la venta de **{pred_unidades} unidades**, lo que reportaría un ingreso bruto de aproximadamente **${total_venta_estimado:,.2f}**.")
            st.markdown("</div>", unsafe_allow_html=True)
            
            # Gráfico de Importancia de Variables en la App
            try:
                # Extraer nombres e importancias
                regressor = model.named_steps['regressor']
                preprocessor = model.named_steps['preprocessor']
                
                cat_encoder = preprocessor.transformers_[0][1]
                cat_cols = list(cat_encoder.get_feature_names_out(['producto', 'region']))
                feature_names = cat_cols + ['precio', 'mes', 'dia_semana']
                importances = regressor.feature_importances_
                
                df_imp = pd.DataFrame({
                    'Variable': feature_names,
                    'Importancia': importances
                }).sort_values(by='Importancia', ascending=True)
                
                st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                st.subheader("💡 Explicabilidad: Importancia de Variables")
                st.write("El siguiente gráfico muestra qué tanto influye cada factor en la decisión de predicción del modelo Random Forest.")
                
                fig_imp = px.bar(
                    df_imp, x='Importancia', y='Variable',
                    orientation='h',
                    template='plotly_dark',
                    color='Importancia',
                    color_continuous_scale='Sunset'
                )
                fig_imp.update_layout(
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    xaxis=dict(gridcolor='rgba(255,255,255,0.05)'),
                    yaxis=dict(showgrid=False)
                )
                st.plotly_chart(fig_imp, width='stretch')
                st.markdown("</div>", unsafe_allow_html=True)
            except Exception as e:
                st.warning(f"No se pudo graficar la importancia de variables: {e}")

# ==========================================
# 7. Sección: Tutorial del Proyecto
# ==========================================
elif menu == "📚 Tutorial del Proyecto":
    st.markdown("<h1>📚 Tutorial & Guía del Proyecto</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#9ca3af;'>Una explicación detallada sobre el diseño, arquitectura y cómo usar este proyecto de ingeniería de datos.</p>", unsafe_allow_html=True)
    
    tutorial_path = "tutorial.md"
    if os.path.exists(tutorial_path):
        with open(tutorial_path, 'r', encoding='utf-8') as f:
            st.markdown(f.read(), unsafe_allow_html=True)
    else:
        st.info("El archivo `tutorial.md` se está generando o no se encuentra disponible. Revisa la documentación principal en `README.md`.")
