import os
import json
from datetime import datetime
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, regexp_replace, to_date, coalesce, trim, upper, when,
    sum as _sum, round as _round, date_format
)

# ---------------------------------------------------------------------------
# CHANGELOG v3:
#   - Nueva función validar_formato_regex_gold(): valida el FORMATO de las
#     columnas de texto en Gold usando expresiones regulares (no solo rangos
#     numéricos como en v2).
#   - Nueva función escribir_gold_con_metadata(): estructura la salida Gold
#     en formato [tabla]/[fecha_ejecucion]/[archivos .parquet] + un
#     _manifest.json con esa misma metadata, como mini catálogo de datos.
# ---------------------------------------------------------------------------

COLUMNAS_BRONZE_REQUERIDAS = {
    "id_transaccion", "id_usuario", "monto_str",
    "fecha_operacion", "categoria_raw", "tipo_movimiento"
}

MESES_ES_A_EN = {
    "ENE": "JAN", "FEB": "FEB", "MAR": "MAR", "ABR": "APR",
    "MAY": "MAY", "JUN": "JUN", "JUL": "JUL", "AGO": "AUG",
    "SEP": "SEP", "OCT": "OCT", "NOV": "NOV", "DIC": "DEC",
}

NOMBRE_TABLA_GOLD = "t_mx_master_financial_health"

# Patrones regex para validar formato en Gold (ajusta si tu convención real
# de id_usuario es distinta a "USR" + 4 dígitos)
PATRON_ID_USUARIO = r'^USR\d{4}$'
PATRON_MES = r'^\d{4}-(0[1-9]|1[0-2])$'


def crear_sesion_spark():
    """Inicializa la sesión de Spark configurando el entorno local de forma óptima."""
    spark = (
        SparkSession.builder
        .appName("BBVA_Financial_Digital_Twin_Medallion")
        .config("spark.sql.ansi.enabled", "false")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .config("spark.sql.shuffle.partitions", "4")   # <-- nueva línea
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark



def procesar_capa_bronze(spark, ruta_origen):
    """
    Capa Bronze (Staging): Ingesta inmutable de transacciones financieras
    preservando su formato crudo con caracteres especiales e inconsistencias de origen.
    """
    print("📥 Cargando Capa Bronze...")
    if not os.path.exists(ruta_origen):
        raise FileNotFoundError(f"No se encontró el archivo de origen en: {ruta_origen}")

    df_bronze = (
        spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .csv(ruta_origen)
    )

    faltantes = COLUMNAS_BRONZE_REQUERIDAS - set(df_bronze.columns)
    if faltantes:
        raise ValueError(
            f"❌ El CSV de origen no tiene las columnas esperadas. Faltan: {faltantes}"
        )

    print(f"✅ Capa Bronze completada. Registros leídos: {df_bronze.count()}")
    return df_bronze


def _normalizar_mes_espanol(columna):
    """Reemplaza abreviaturas de mes en español por su equivalente en inglés
    para que to_date() las pueda parsear sin depender del locale del sistema."""
    columna_normalizada = columna
    for es, en in MESES_ES_A_EN.items():
        columna_normalizada = regexp_replace(columna_normalizada, f"(?i){es}", en)
    return columna_normalizada


def procesar_capa_silver(df_bronze, ruta_salida_parquet):
    """
    Capa Silver (Cleansing): Tratamiento y tipado estricto de datos con PySpark.
    Todas las columnas limpias se calculan en un solo select() en vez de
    encadenar varios withColumn(), para reducir el número de nodos "Project"
    en el plan lógico de Spark.
    """
    print("🧹 Iniciando procesamiento de Capa Silver...")
    registros_bronze = df_bronze.count()

    df_bronze = df_bronze.dropDuplicates(["id_transaccion"])

    fecha_normalizada = _normalizar_mes_espanol(upper(col("fecha_operacion")))

    df_silver_final = df_bronze.select(
        col("id_transaccion"),
        col("id_usuario"),
        regexp_replace(
            regexp_replace(col("monto_str"), r"[\$,]", ""),
            r"\s*MXN\s*", ""
        ).cast("double").alias("monto"),
        coalesce(
            to_date(col("fecha_operacion"), "yyyy-MM-dd"),
            to_date(col("fecha_operacion"), "dd/MM/yyyy"),
            to_date(col("fecha_operacion"), "MM-dd-yyyy"),
            to_date(fecha_normalizada, "dd-MMM-yyyy"),
            to_date(col("fecha_operacion"), "yyyy/MM/dd"),
        ).alias("fecha"),
        trim(regexp_replace(col("categoria_raw"), r"[^a-zA-Z0-9áéíóúÁÉÍÓÚñÑ ]", "")).alias("categoria"),
        when(upper(col("tipo_movimiento")).isin("ABONO", "INGRESO", "CREDITO", "CR"), "INGRESO")
        .when(upper(col("tipo_movimiento")).isin("CARGO", "EGRESO", "DEBITO", "DB"), "EGRESO")
        .otherwise(None).alias("tipo_transaccion")
    ).na.drop(subset=["monto", "fecha", "tipo_transaccion"])

    registros_limpios = df_silver_final.count()
    descartados = registros_bronze - registros_limpios
    if descartados > 0:
        print(f"⚠️ Registros descartados en Silver (duplicados o monto/fecha/tipo inválidos): {descartados}")

    df_silver_final.write.mode("overwrite").parquet(ruta_salida_parquet)
    print(f"✅ Capa Silver procesada y exportada en Parquet. Registros limpios: {registros_limpios}")
    return df_silver_final


def validar_calidad_gold(df_gold):
    """
    Reglas de calidad sobre RANGOS y CONSISTENCIA de negocio en la Capa Gold.
    Críticas detienen el pipeline; advertencias solo se registran.
    """
    print("🔍 Ejecutando reglas de calidad (rangos) sobre Capa Gold...")
    total_filas = df_gold.count()
    errores_criticos = []
    advertencias = []

    nulos_llave = df_gold.filter(col("id_usuario").isNull() | col("mes").isNull()).count()
    if nulos_llave > 0:
        errores_criticos.append(f"{nulos_llave} fila(s) con id_usuario o mes nulo")

    duplicados = total_filas - df_gold.dropDuplicates(["id_usuario", "mes"]).count()
    if duplicados > 0:
        errores_criticos.append(f"{duplicados} fila(s) duplicada(s) en (id_usuario, mes)")

    montos_negativos = df_gold.filter((col("total_ingresos") < 0) | (col("total_egresos") < 0)).count()
    if montos_negativos > 0:
        errores_criticos.append(f"{montos_negativos} fila(s) con ingresos o egresos negativos")

    ratio_extremo = df_gold.filter(col("ratio_endeudamiento") > 300).count()
    if ratio_extremo > 0:
        advertencias.append(f"{ratio_extremo} usuario(s)-mes con ratio_endeudamiento > 300% (revisar manualmente)")

    sin_ingresos = df_gold.filter(col("total_ingresos") == 0).count()
    if sin_ingresos > 0:
        advertencias.append(f"{sin_ingresos} fila(s) con total_ingresos en 0")

    for a in advertencias:
        print(f"   ⚠️ ADVERTENCIA: {a}")

    if errores_criticos:
        for e in errores_criticos:
            print(f"   ❌ CRÍTICO: {e}")
        raise ValueError("La Capa Gold no pasó las reglas de calidad críticas. Pipeline detenido antes de publicar.")

    print(f"✅ Calidad de rangos verificada sobre {total_filas} fila(s). {len(advertencias)} advertencia(s), 0 errores críticos.")


def validar_formato_regex_gold(df_gold):
    """
    Reglas de calidad sobre el FORMATO de columnas de texto en Gold, usando
    expresiones regulares. Distinto a validar_calidad_gold(): ahí se validan
    rangos numéricos, aquí se valida que el TEXTO tenga la forma correcta
    (ej. un id_usuario mal formado pasaría las reglas de rango sin problema,
    pero rompería un JOIN con otra tabla más adelante).
    """
    print("🔎 Validando formato de columnas con expresiones regulares...")
    total_filas = df_gold.count()
    errores_formato = []

    invalidos_usuario = df_gold.filter(~col("id_usuario").rlike(PATRON_ID_USUARIO)).count()
    if invalidos_usuario > 0:
        errores_formato.append(
            f"{invalidos_usuario} fila(s) con id_usuario que no cumple el patrón {PATRON_ID_USUARIO}"
        )

    invalidos_mes = df_gold.filter(~col("mes").rlike(PATRON_MES)).count()
    if invalidos_mes > 0:
        errores_formato.append(
            f"{invalidos_mes} fila(s) con mes que no cumple el formato yyyy-MM"
        )

    if errores_formato:
        for e in errores_formato:
            print(f"   ❌ FORMATO INVÁLIDO: {e}")
        raise ValueError("La Capa Gold no pasó las reglas de formato (regex). Pipeline detenido antes de publicar.")

    print(f"✅ Formato verificado con regex sobre {total_filas} fila(s). Sin inconsistencias.")


def escribir_gold_con_metadata(df_gold_final, ruta_base_gold):
    """
    Escribe la Capa Gold estructurada como:
        [ruta_base_gold]/[nombre_de_la_tabla]/fecha_ejecucion=[YYYY-MM-DD]/
            archivo1.parquet, archivo2.parquet, ...
            _manifest.json   <- metadata: tabla, fecha, archivos generados

    El _manifest.json actúa como un mini catálogo de datos: describe qué
    tabla es, cuándo se generó y qué archivos la componen, para que un
    proceso o asistente de IA pueda descubrir la tabla sin adivinar rutas.
    """
    fecha_ejecucion = datetime.now().strftime("%Y-%m-%d")
    ruta_tabla = os.path.join(ruta_base_gold, NOMBRE_TABLA_GOLD, f"fecha_ejecucion={fecha_ejecucion}")

    df_gold_final.coalesce(1).write.mode("overwrite").parquet(ruta_tabla)

    archivos_generados = sorted(
        f for f in os.listdir(ruta_tabla) if f.endswith(".parquet")
    )

    manifest = {
        "nombre_de_la_tabla": NOMBRE_TABLA_GOLD,
        "fecha_de_ejecucion": fecha_ejecucion,
        "archivos_parquet": archivos_generados,
        "ruta": ruta_tabla,
    }

    ruta_manifest = os.path.join(ruta_tabla, "_manifest.json")
    with open(ruta_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"🗂️  Metadata escrita en: {ruta_manifest}")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))

    return manifest


def procesar_capa_gold(df_silver, ruta_base_gold, granularidad_mensual=True):
    """
    Capa Gold (Master): Agregaciones dimensionales analíticas por cliente.
    Valida rangos y formato antes de publicar, y estructura la salida con
    metadata (tabla, fecha de ejecución, archivos).
    """
    print("🥇 Consolidando variables analíticas en la Capa Gold...")

    llaves_agrupacion = ["id_usuario"]
    if granularidad_mensual:
        df_silver = df_silver.select("*", date_format(col("fecha"), "yyyy-MM").alias("mes"))
        llaves_agrupacion.append("mes")

    df_kpis = df_silver.groupBy(*llaves_agrupacion).agg(
        _round(_sum(when(col("tipo_transaccion") == "INGRESO", col("monto")).otherwise(0)), 2).alias("total_ingresos"),
        _round(_sum(when(col("tipo_transaccion") == "EGRESO", col("monto")).otherwise(0)), 2).alias("total_egresos")
    )

    df_gold_final = df_kpis.select(
        "*",
        _round(col("total_ingresos") - col("total_egresos"), 2).alias("capacidad_ahorro"),
        when(col("total_ingresos") > 0,
             _round((col("total_egresos") / col("total_ingresos")) * 100, 2))
        .otherwise(100.0).alias("ratio_endeudamiento")
    )

    df_gold_final = df_gold_final.cache()

    validar_calidad_gold(df_gold_final)
    validar_formato_regex_gold(df_gold_final)

    escribir_gold_con_metadata(df_gold_final, ruta_base_gold)

    print("✅ Capa Gold generada, validada y estructurada exitosamente.")
    df_gold_final.show(5)

    df_gold_final.unpersist()
    return df_gold_final


if __name__ == "__main__":
    # Rutas relativas a ESTE archivo: funciona sin importar desde dónde lo corras.
    from pathlib import Path
    BASE = Path(__file__).resolve().parent
    path_bronze_csv = str(BASE / "data" / "bronze" / "transacciones_bronze.csv")
    path_silver_parquet = str(BASE / "data" / "silver" / "t_mx_clean_financial_transactions.parquet")
    path_gold_base = str(BASE / "data" / "gold")  # carpeta base; adentro queda [tabla]/fecha_ejecucion=.../

    spark_session = crear_sesion_spark()

    try:
        df_b = procesar_capa_bronze(spark_session, path_bronze_csv)
        df_s = procesar_capa_silver(df_b, path_silver_parquet)
        df_g = procesar_capa_gold(df_s, path_gold_base, granularidad_mensual=True)

    finally:
        spark_session.stop()
        print("🔌 Sesión de Spark cerrada de forma segura.")
