# OcupaPerú — Dashboard predictivo de ocupación hotelera

**Minería de Datos · UNMSM-FISI · 2026-I · Dr. José Herrera**

Predicción de ocupación hotelera en el eje andino (Cusco–Puno–Arequipa) con un modelo
nacional entrenado sobre los 25 departamentos del Perú.

**Fuente:** MINCETUR — Indicadores de Ocupabilidad (datosabiertos.gob.pe), 11 archivos
anuales 2015 → 2025-S1. Dataset construido por el grupo: 61,890 filas crudas → 23,702 analíticas.

## Cómo correrlo

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (Mac/Linux: source .venv/bin/activate)

pip install -r requirements.txt
python entrenar.py                # entrena y genera models/  (~2 min, UNA sola vez)
streamlit run app.py              # abre http://localhost:8501
```

**Importante:** `entrenar.py` genera los `.pkl` con TUS versiones de librerías.
Los `.pkl` son binarios atados a la versión de xgboost/sklearn con que se guardaron:
si usas unos entrenados en otra máquina puede salir `XGBoostError: input stream corrupted`.
Entrenando localmente ese problema no existe.

## Estructura

```
├── app.py                          # Dashboard (4 paneles)
├── entrenar.py                     # Entrena los modelos EN TU MÁQUINA -> genera models/
├── requirements.txt
├── ocupaperu_analitico.csv         # 23,702 filas x 31 features
├── ocupaperu_serie.csv             # 126 meses (TNOH + arribos)
├── ocupaperu_serie_dep.csv         # series por departamento
├── ocupaperu_perfil_dep.csv        # perfiles para clustering
├── models/                         # artefactos PRE-ENTRENADOS (.pkl)
├── notebooks/
│   ├── OcupaPeru_Fase3_Preparacion.ipynb
│   └── OcupaPeru_Fase4_Modelado.ipynb
└── consultas.db                    # SQLite del CRUD (se crea solo)
```

El dashboard **nunca entrena**: solo carga los `.pkl` y predice.

## Los 4 paneles

| Panel | Contenido |
|---|---|
| 1 · EDA + Clustering | Descriptivos, histograma, correlación, boxplots · K-means de temporadas (silueta 0.499) y de departamentos (0.287) + DBSCAN |
| 2 · Predictivo | 5 clasificadores + 5 regresores comparados · matriz de confusión · SHAP · predicción interactiva |
| 3 · Pronóstico | Media móvil vs Holt-Winters vs SARIMA · MAPE y RMSE · pronóstico a 6 meses |
| 4 · CRUD | Formulario de predicción + guardar/listar/editar/eliminar con timestamp (SQLite) |

## Resultados

| Tarea | Ganador | Métrica |
|---|---|---|
| Clasificación (alta ocupación) | XGBoost | **F1 = 0.803** · ROC-AUC = 0.953 |
| Regresión (% ocupación) | XGBoost | RMSE = 6.41 · R² = 0.824 |
| Clustering de temporadas | K-means (k=3) | Silueta = **0.499** |
| Pronóstico de arribos | SARIMA(1,1,1)(1,1,1,12) | **MAPE = 4.50%** |
| Pronóstico de TNOH | Holt-Winters | **MAPE = 3.11%** |

## Decisiones que hay que poder defender

1. **Schema drift** — MINCETUR cambió todos los nombres de columna en 2024. Un `concat()` sin
   normalizar falla en silencio (46 columnas medio vacías).
2. **Data leakage** — `PORCENTAJE_TNOC` (r ≈ 0.93) y `TOTAL_PERNOCT` reconstruyen el target.
   **Excluidas.** Al sacarlas, el ROC-AUC bajó de ~0.99 a 0.953: el 0.99 era mentira.
3. **Split temporal, no aleatorio** — train 2016–2023, test 2024–2025. Un split random filtraría
   el futuro al pasado.
4. **Umbral 0.45, no 0.5** — el FN (no anticipar un mes lleno) daña la reputación del hotel;
   el FP solo cuesta planilla. Priorizamos recall.
5. **Sesgo de supervivencia** — en el COVID el TNOH no cayó a 0 (los hoteles cerrados salen del
   denominador). Los arribos sí: **−91%** en abril 2020.
