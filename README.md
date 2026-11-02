# Digital Twin Financiero (Medallion + IA)

Pipeline PySpark Medallion (Bronze → Silver → Gold) + app Streamlit que lee Gold con DuckDB
y usa Gemini para recomendaciones y preguntas en español.

## Estructura

```
medallion-bbva/
├── Medallionv3.py          # Pipeline PySpark (Bronze/Silver/Gold + calidad + manifest)
├── app.py                  # Frontend Streamlit
├── db.py                   # DuckDB sobre el Parquet de Gold
├── ai/
│   ├── assistant.py        # Lógica: indicadores, pregunta -> SQL -> respuesta (sirve para cualquier IA)
│   └── llm_gemini.py       # Proveedor Gemini (después: llm_claude.py)
├── data/
│   ├── bronze/transacciones_bronze.csv
│   ├── silver/             # lo genera el pipeline
│   └── gold/               # lo genera el pipeline: t_mx_master_financial_health/fecha_ejecucion=.../
├── make_demo_data.py       # (opcional) datos de prueba para la app
├── requirements.txt        # app
├── requirements-pipeline.txt  # solo pipeline (pyspark)
└── .env                    # tu llave (lo creas tú; NO se sube a GitHub)
```

## Orden recomendado (un paso a la vez)

### 0. Instalar (una sola vez)
En VS Code, abre la carpeta y una terminal:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```
Si PowerShell bloquea el activate: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
Abre `.env` y pega tu `GOOGLE_API_KEY` (solo ahí, nunca en `.env.example`).

### 1. Generar Gold
**Opción A, pipeline en tu compu** (necesita Java 17 y, en Windows, winutils/HADOOP_HOME para que Spark escriba Parquet):
```powershell
pip install -r requirements-pipeline.txt
python Medallionv3.py
```
Debe terminar con: Bronze 800, Silver 760, Gold 336 filas, 0 errores críticos.

**Opción B, sin Spark en local:** corre el pipeline en Colab y copia la carpeta
`t_mx_master_financial_health` a `data/gold/`.

**Solo para probar la app sin nada:** `python make_demo_data.py` (si luego generas Gold real,
la app usa la real y ignora la demo).

### 2. Dashboard (sin IA)
```powershell
streamlit run app.py
```
Se abre en http://localhost:8501. Revisa que los usuarios y las gráficas coincidan con tu Gold.
Si la IA no está configurada, la app lo avisa pero el dashboard funciona.

### 3. IA
Con `GOOGLE_API_KEY` en `.env`: botón **Dame recomendaciones** y chat. Cada recomendación se
guarda en `cache/` y se usa como respaldo si falla internet/API en la demo.

## Notas sobre los datos
- `ratio_endeudamiento` en Gold es en realidad el **ratio de gasto** (egresos / ingresos × 100) y vale
  100 de relleno cuando el mes no tiene ingresos. La app lo trata como "dato incompleto".
- En el dataset de ejemplo ~69% de los usuario-mes no tienen ingresos registrados.
