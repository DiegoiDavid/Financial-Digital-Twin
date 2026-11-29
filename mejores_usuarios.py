import db

con = db.get_connection()
sql = """
SELECT id_usuario,
       ROUND(AVG(CASE WHEN total_ingresos > 0 THEN total_ingresos END)) AS ingreso,
       ROUND(AVG(total_egresos)) AS gasto,
       ROUND(AVG(CASE WHEN total_ingresos > 0 THEN total_ingresos END) - AVG(total_egresos)) AS flujo
FROM t_mx_master_financial_health
GROUP BY 1
ORDER BY flujo DESC
LIMIT 5
"""
print(con.execute(sql).df())