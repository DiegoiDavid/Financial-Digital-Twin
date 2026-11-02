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


## Notas sobre los datos
- `ratio_endeudamiento` en Gold es en realidad el **ratio de gasto** (egresos / ingresos × 100) y vale
  100 de relleno cuando el mes no tiene ingresos. La app lo trata como "dato incompleto".
- En el dataset de ejemplo ~69% de los usuario-mes no tienen ingresos registrados.
