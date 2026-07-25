"""
OcupaPerú — Dashboard predictivo de ocupación hotelera
Minería de Datos · UNMSM-FISI · 2026-I

Uso:  streamlit run app.py
"""
import os
import sqlite3
import tempfile
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ──────────────────────────────────────────────────────────────
# CONFIGURACIÓN
# ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="OcupaPerú", page_icon="🏨", layout="wide")

GRANATE, ORO, AZUL, VERDE = "#8B1A1A", "#C8A951", "#2E4057", "#5B8C5A"
PALETA = [GRANATE, ORO, AZUL, VERDE, "#A64B2A"]
# Rutas relativas a este archivo: en Streamlit Cloud el working directory
# no siempre es la carpeta del app, y las rutas relativas simples fallan.
BASE = Path(__file__).parent

# En Streamlit Cloud el disco es EFÍMERO: la BD se borra al reiniciar la app.
# Sirve para la demo (persiste durante la sesión), no como almacén definitivo.
EN_CLOUD = os.environ.get("HOSTNAME", "").startswith("streamlit") or \
           os.path.exists("/mount/src")
DB = str(Path(tempfile.gettempdir()) / "consultas.db") if EN_CLOUD else str(BASE / "consultas.db")
MESES = {1: "Enero", 2: "Febrero", 3: "Marzo", 4: "Abril", 5: "Mayo", 6: "Junio",
         7: "Julio", 8: "Agosto", 9: "Setiembre", 10: "Octubre", 11: "Noviembre", 12: "Diciembre"}


# ──────────────────────────────────────────────────────────────
# CARGA (cacheada: el dashboard NUNCA entrena, solo carga)
# ──────────────────────────────────────────────────────────────
@st.cache_data
def cargar_datos():
    df = pd.read_csv(BASE / "ocupaperu_analitico.csv", parse_dates=["FECHA"])
    serie = pd.read_csv(BASE / "ocupaperu_serie.csv", parse_dates=["FECHA"])
    serie_dep = pd.read_csv(BASE / "ocupaperu_serie_dep.csv", parse_dates=["FECHA"])
    perfil = pd.read_csv(BASE / "models" / "clusters_departamentos.csv", index_col=0)
    temporadas = pd.read_csv(BASE / "models" / "clusters_temporadas.csv", index_col=0)
    res_clf = pd.read_csv(BASE / "models" / "resultados_clasificacion.csv")
    res_reg = pd.read_csv(BASE / "models" / "resultados_regresion.csv")
    shap_imp = pd.read_csv(BASE / "models" / "shap_importancia.csv")
    cm = np.load(BASE / "models" / "matriz_confusion.npy")
    pron = pd.read_csv(BASE / "models" / "pronostico_6meses.csv", index_col=0, parse_dates=True)
    res_arr = pd.read_csv(BASE / "models" / "resultados_serie_ARRIBOS.csv")
    res_tnoh = pd.read_csv(BASE / "models" / "resultados_serie_TNOH_NACIONAL.csv")
    pred_reg = pd.read_csv(BASE / "models" / "predicciones_regresion.csv", parse_dates=["FECHA"])
    return (df, serie, serie_dep, perfil, temporadas, res_clf, res_reg,
            shap_imp, cm, pron, res_arr, res_tnoh, pred_reg)


@st.cache_resource
def cargar_modelos():
    return (joblib.load(BASE / "models" / "modelo_clasificacion.pkl"),
            joblib.load(BASE / "models" / "modelo_regresion.pkl"),
            joblib.load(BASE / "models" / "features.pkl"),
            joblib.load(BASE / "models" / "umbral.pkl"))


(df, serie, serie_dep, perfil, temporadas, res_clf, res_reg,
 shap_imp, cm, pron, res_arr, res_tnoh, pred_reg) = cargar_datos()
modelo_clf, modelo_reg, FEATURES, UMBRAL = cargar_modelos()

P75 = df.PORCENTAJE_TNOH.quantile(0.75)
DEPTOS = sorted(df.DEPARTAMENTO.unique())
CLASES = sorted(df.CLASE.unique())
CATEGS = sorted(df.CATEGORIA.unique())


# ──────────────────────────────────────────────────────────────
# CRUD — SQLite local
# ──────────────────────────────────────────────────────────────
def init_db():
    con = sqlite3.connect(DB)
    con.execute("""CREATE TABLE IF NOT EXISTS consultas (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        departamento TEXT, clase TEXT, categoria TEXT,
        mes INTEGER, anio INTEGER,
        prediccion TEXT, probabilidad REAL, tnoh_estimado REAL,
        timestamp TEXT)""")
    con.commit()
    con.close()


def crud(accion, **kw):
    con = sqlite3.connect(DB)
    cur = con.cursor()
    if accion == "create":
        cur.execute("""INSERT INTO consultas
            (departamento, clase, categoria, mes, anio, prediccion, probabilidad, tnoh_estimado, timestamp)
            VALUES (?,?,?,?,?,?,?,?,?)""",
                    (kw["departamento"], kw["clase"], kw["categoria"], kw["mes"], kw["anio"],
                     kw["prediccion"], kw["probabilidad"], kw["tnoh_estimado"],
                     datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    elif accion == "update":
        cur.execute("""UPDATE consultas SET departamento=?, clase=?, categoria=?, mes=?, anio=?,
                       prediccion=?, probabilidad=?, tnoh_estimado=?, timestamp=? WHERE id=?""",
                    (kw["departamento"], kw["clase"], kw["categoria"], kw["mes"], kw["anio"],
                     kw["prediccion"], kw["probabilidad"], kw["tnoh_estimado"],
                     datetime.now().strftime("%Y-%m-%d %H:%M:%S"), kw["id"]))
    elif accion == "delete":
        cur.execute("DELETE FROM consultas WHERE id=?", (kw["id"],))
    con.commit()
    out = pd.read_sql("SELECT * FROM consultas ORDER BY id DESC", con)
    con.close()
    return out


def leer_consultas():
    con = sqlite3.connect(DB)
    out = pd.read_sql("SELECT * FROM consultas ORDER BY id DESC", con)
    con.close()
    return out


init_db()


# ──────────────────────────────────────────────────────────────
# CONSTRUCCIÓN DEL VECTOR DE FEATURES (para predecir un caso nuevo)
# ──────────────────────────────────────────────────────────────
def construir_features(departamento, clase, categoria, mes, anio):
    """Arma las 68 columnas EN EL MISMO ORDEN que vio el modelo al entrenar.

    Los rezagos salen del historial real de ese perfil: son datos PASADOS,
    conocidos antes del mes que se predice. Eso es lo que los hace legítimos.
    """
    h = df[(df.DEPARTAMENTO == departamento) & (df.CLASE == clase) &
           (df.CATEGORIA == categoria)].sort_values("FECHA")
    if h.empty:
        return None, "No hay historial para esa combinación (ese tipo de hospedaje no existe en ese departamento)."

    ult = h.iloc[-1]
    mismo_mes = h[h.MES == mes]

    f = {
        "MES": mes,
        "MES_SIN": np.sin(2 * np.pi * mes / 12),
        "MES_COS": np.cos(2 * np.pi * mes / 12),
        "TRIMESTRE": (mes - 1) // 3 + 1,
        "ES_FIESTAS_PATRIAS": int(mes == 7),
        "ES_SEMANA_SANTA": int(mes in (3, 4)),
        "ES_FIN_DE_ANIO": int(mes in (12, 1)),
        "ES_TEMPORADA_SECA": int(mes in (5, 6, 7, 8, 9)),
        "ES_COVID": 0,
        "ES_POST_COVID": 1,
        "T": (anio - 2015) * 12 + mes,
        "ANIO": anio,
        # rezagos: del historial del perfil
        "TNOH_LAG1": ult.PORCENTAJE_TNOH,
        "TNOH_LAG3": h.PORCENTAJE_TNOH.iloc[-3] if len(h) >= 3 else ult.PORCENTAJE_TNOH,
        "TNOH_LAG12": mismo_mes.PORCENTAJE_TNOH.iloc[-1] if len(mismo_mes) else h.PORCENTAJE_TNOH.mean(),
        "TNOH_MM3": h.PORCENTAJE_TNOH.tail(3).mean(),
        "TNOH_MM12": h.PORCENTAJE_TNOH.tail(12).mean(),
        # estructura: lo último conocido del perfil
        "NUMERO_ESTABLECIMIENTOS": ult.NUMERO_ESTABLECIMIENTOS,
        "NUMERO_HABITACIONES": ult.NUMERO_HABITACIONES,
        "HAB_POR_ESTAB": ult.HAB_POR_ESTAB,
        "PLAZAS_POR_HAB": ult.PLAZAS_POR_HAB,
        "LOG_ESTAB": ult.LOG_ESTAB,
        "LOG_HAB": ult.LOG_HAB,
        "N_ESTRELLAS": ult.N_ESTRELLAS,
        # perfil histórico del departamento
        "DEP_PCT_EXT_HIST": ult.DEP_PCT_EXT_HIST,
        "DEP_TNOH_HIST": ult.DEP_TNOH_HIST,
        "DEP_ESTACIONALIDAD": ult.DEP_ESTACIONALIDAD,
    }
    f["DELTA_YOY"] = f["TNOH_LAG1"] - f["TNOH_LAG12"]

    x = pd.DataFrame([f])
    for col in FEATURES:                       # one-hot en el orden exacto del entrenamiento
        if col not in x.columns:
            x[col] = 0
    for pref, val in [("DEPARTAMENTO_", departamento), ("CLASE_", clase), ("CATEGORIA_", categoria)]:
        if pref + val in FEATURES:
            x[pref + val] = 1
    return x[FEATURES], None


def predecir(departamento, clase, categoria, mes, anio):
    x, err = construir_features(departamento, clase, categoria, mes, anio)
    if err:
        return None, err
    proba = float(modelo_clf.predict_proba(x)[0, 1])
    return {
        "prediccion": "ALTA OCUPACIÓN" if proba >= UMBRAL else "Ocupación normal",
        "probabilidad": proba,
        "tnoh_estimado": float(modelo_reg.predict(x)[0]),
    }, None


# ──────────────────────────────────────────────────────────────
# CABECERA
# ──────────────────────────────────────────────────────────────
st.title("🏨 OcupaPerú")
st.caption("Predicción de ocupación hotelera en el eje andino (Cusco–Puno–Arequipa) · "
           "modelo nacional sobre 25 departamentos · MINCETUR 2015–2025")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Registros", f"{len(df):,}")
c2.metric("Meses de historia", f"{serie.FECHA.nunique()}")
c3.metric("F1 · alta ocupación", f"{res_clf.F1.max():.3f}")
c4.metric("MAPE · arribos", f"{res_arr['MAPE_%'].min():.2f}%")

p1, p2, p3, p4 = st.tabs([
    "📊 Panel 1 · EDA + Clustering",
    "🎯 Panel 2 · Predictivo + SHAP",
    "📈 Panel 3 · Pronóstico",
    "💾 Panel 4 · CRUD de consultas",
])


# ══════════════════════════════════════════════════════════════
# PANEL 1 — EDA + CLUSTERING
# ══════════════════════════════════════════════════════════════
with p1:
    st.subheader("Estadísticas descriptivas")
    st.dataframe(df[["PORCENTAJE_TNOH", "NUMERO_ESTABLECIMIENTOS", "NUMERO_HABITACIONES",
                     "N_ESTRELLAS"]].describe().T.round(2), use_container_width=True)

    a, b = st.columns(2)
    with a:
        fig = px.histogram(df, x="PORCENTAJE_TNOH", nbins=60,
                           title="Distribución del TNOH", color_discrete_sequence=[AZUL])
        fig.add_vline(x=P75, line_dash="dash", line_color=GRANATE,
                      annotation_text=f"p75 = {P75:.1f}% → corte del target")
        st.plotly_chart(fig, use_container_width=True)
    with b:
        num = ["PORCENTAJE_TNOH", "TNOH_LAG1", "TNOH_LAG12", "TNOH_MM12",
               "NUMERO_ESTABLECIMIENTOS", "N_ESTRELLAS", "DEP_PCT_EXT_HIST"]
        fig = px.imshow(df[num].corr().round(2), text_auto=True, aspect="auto",
                        color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                        title="Mapa de correlación (sin variables con leakage)")
        st.plotly_chart(fig, use_container_width=True)

    a, b = st.columns(2)
    with a:
        d = df[df.DEPARTAMENTO.isin(["CUSCO", "PUNO", "AREQUIPA"])]
        fig = px.box(d, x="DEPARTAMENTO", y="PORCENTAJE_TNOH", color="DEPARTAMENTO",
                     title="TNOH — eje andino", color_discrete_sequence=PALETA)
        st.plotly_chart(fig, use_container_width=True)
    with b:
        fig = px.box(df[df.N_ESTRELLAS > 0], x="N_ESTRELLAS", y="PORCENTAJE_TNOH",
                     title="TNOH por categoría de estrellas", color_discrete_sequence=[ORO])
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("🔵 Clustering de TEMPORADAS (K-means, k=3)")
    st.caption("Silueta = 0.499 — el clustering principal. Agrupa los 12 meses por perfil de demanda.")

    t = temporadas.reset_index()
    t["MES_NOM"] = t.MES.map(MESES)
    t["CLUSTER"] = t.CLUSTER.astype(str)
    fig = px.scatter(t, x="MES_NOM", y="TNOH", color="CLUSTER",
                 title="Temporadas turísticas identificadas",
                 color_discrete_sequence=PALETA, labels={"TNOH": "TNOH promedio (%)", "MES_NOM": ""})
    st.plotly_chart(fig, use_container_width=True)

    for c in sorted(temporadas.CLUSTER.unique()):
        m = [MESES[i] for i in temporadas[temporadas.CLUSTER == c].index]
        st.write(f"**Temporada {c}:** {', '.join(m)} — TNOH promedio "
                 f"{temporadas[temporadas.CLUSTER == c].TNOH.mean():.1f}%")

    st.markdown("---")
    st.subheader("🔵 Clustering de DEPARTAMENTOS (K-means vs DBSCAN)")
    st.caption("Silueta K-means = 0.287 · DBSCAN = 0.143 → K-means gana, pero la estructura "
               "es más débil que la de temporadas.")

    pf = perfil.reset_index().rename(columns={"index": "DEPARTAMENTO"})
    pf["CLUSTER"] = pf.CLUSTER.astype(str)
    fig = px.scatter(pf, x="PCT_EXTRANJEROS", y="TNOH", color="CLUSTER", size="LOG_ESTAB",
                     text="DEPARTAMENTO", color_discrete_sequence=PALETA,
                     labels={"PCT_EXTRANJEROS": "% arribos extranjeros", "TNOH": "TNOH promedio (%)"},
                     title="Perfil turístico por departamento")
    fig.update_traces(textposition="top center", textfont_size=9)
    st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════
# PANEL 2 — PREDICTIVO
# ══════════════════════════════════════════════════════════════
with p2:
    st.subheader("Comparación de 5 modelos")
    tab_c, tab_r = st.tabs(["Clasificación (alta ocupación)", "Regresión (% de ocupación)"])

    with tab_c:
        st.dataframe(res_clf.round(3), use_container_width=True, hide_index=True)
        ganador = res_clf.iloc[0].Modelo
        st.success(f"**Ganador: {ganador}** — F1 = {res_clf.iloc[0].F1:.3f} · "
                   f"ROC-AUC = {res_clf.iloc[0].ROC_AUC:.3f}")

        a, b = st.columns([1, 1])
        with a:
            fig = go.Figure(go.Heatmap(
                z=cm, x=["Predicho: Normal", "Predicho: Alta"], y=["Real: Normal", "Real: Alta"],
                colorscale="Reds", text=cm, texttemplate="%{text}", showscale=False))
            fig.update_layout(title="Matriz de confusión", height=340)
            st.plotly_chart(fig, use_container_width=True)
        with b:
            tn, fp, fn, tp = cm.ravel()
            st.markdown(f"""
            | | |
            |---|---|
            | Verdaderos negativos (TN) | **{tn:,}** |
            | Falsos positivos (FP) | **{fp:,}** |
            | Falsos negativos (FN) | **{fn:,}** |
            | Verdaderos positivos (TP) | **{tp:,}** |

            **¿Qué error cuesta más?** El **FN**: el modelo dijo "normal",
            llegó lleno, el hotel no contrató → servicio colapsado y daño
            reputacional. El FP solo cuesta un mes de planilla.

            Por eso el umbral es **{UMBRAL}**, no 0.5: sacrificamos precisión
            para ganar recall en la clase "alta ocupación".
            """)

    with tab_r:
        st.dataframe(res_reg.round(3), use_container_width=True, hide_index=True)
        st.warning("**Hallazgo honesto:** Random Forest y XGBoost dan el MISMO RMSE (6.405 vs 6.406), "
                   "y la Regresión Lineal queda a 0.02. El modelo complejo casi no aporta precisión. "
                   "Elegimos XGBoost por coste: RF pesaba 343 MB y tardaba 65 s; XGBoost pesa <1 MB y tarda 1.2 s.")

        MODELOS_REG = [c for c in pred_reg.columns
                       if c not in ("real", "DEPARTAMENTO", "MES", "FECHA")]
        msel = st.selectbox("Modelo a graficar", MODELOS_REG,
                            index=MODELOS_REG.index("XGBoost") if "XGBoost" in MODELOS_REG else 0)
        yv, yp = pred_reg["real"], pred_reg[msel]
        resid = yv - yp
        r2 = 1 - (resid ** 2).sum() / ((yv - yv.mean()) ** 2).sum()
        rmse = float(np.sqrt((resid ** 2).mean()))

        g1, g2, g3 = st.columns(3)
        g1.metric("R²", f"{r2:.3f}")
        g2.metric("RMSE", f"{rmse:.2f} pts de TNOH")
        g3.metric("Error medio", f"{resid.mean():+.2f} pts", help="Cerca de 0 = sin sesgo sistemático")

        a, b = st.columns(2)
        with a:
            # Real vs predicho
            fig = px.scatter(pred_reg, x="real", y=msel, opacity=0.35,
                             color_discrete_sequence=[AZUL],
                             labels={"real": "TNOH real (%)", msel: "TNOH predicho (%)"},
                             title=f"Real vs. predicho — {msel} (R² = {r2:.3f})")
            lim = [0, float(max(yv.max(), yp.max())) * 1.02]
            fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", name="Predicción perfecta",
                                     line=dict(color=GRANATE, dash="dash")))
            st.plotly_chart(fig, use_container_width=True)
        with b:
            # Residuos vs predicho
            fig = px.scatter(x=yp, y=resid, opacity=0.35, color_discrete_sequence=[VERDE],
                             labels={"x": "TNOH predicho (%)", "y": "Residuo (real − predicho)"},
                             title="Residuos — ¿el error es aleatorio o tiene patrón?")
            fig.add_hline(y=0, line_dash="dash", line_color=GRANATE)
            st.plotly_chart(fig, use_container_width=True)

        a, b = st.columns(2)
        with a:
            fig = px.histogram(x=resid, nbins=50, color_discrete_sequence=[ORO],
                               labels={"x": "Residuo (puntos de TNOH)"},
                               title="Distribución de los residuos")
            fig.add_vline(x=0, line_dash="dash", line_color=GRANATE)
            st.plotly_chart(fig, use_container_width=True)
        with b:
            comp = res_reg.sort_values("RMSE", ascending=False)
            fig = px.bar(comp, x="RMSE", y="Modelo", orientation="h",
                         color_discrete_sequence=[GRANATE],
                         title="RMSE de los 5 regresores (menor es mejor)")
            st.plotly_chart(fig, use_container_width=True)

        st.info("**Cómo leer los residuos.** Si el error fuera puramente aleatorio, la nube estaría "
                "repartida alrededor de 0 sin forma. No lo está: hay **regresión a la media**. "
                "Medido por cuartil de ocupación real (XGBoost):\n\n"
                "- Cuartil bajo → residuo medio **−2.55** pts (el modelo **sobreestima**)\n"
                "- Cuartil alto → residuo medio **+4.48** pts (el modelo **subestima**)\n\n"
                "Es decir: el modelo **se queda corto justo en los meses llenos**, que son los que "
                "importan. Esa es la limitación real de la regresión, y es la razón por la que el "
                "problema se atacó **además** como clasificación: para decidir si contratar personal, "
                "acertar el *umbral* ('¿será alta ocupación?') importa más que acertar el decimal.")

    st.markdown("---")
    st.subheader("🧠 SHAP — ¿qué empuja la predicción?")

    a, b = st.columns([2, 1])
    with a:
        top = shap_imp.head(15).sort_values("shap_medio")
        fig = px.bar(top, x="shap_medio", y="feature", orientation="h",
                     title="Importancia global (|SHAP| medio)", color_discrete_sequence=[GRANATE])
        st.plotly_chart(fig, use_container_width=True)
    with b:
        st.markdown("""
        **`TNOH_LAG1` domina. ¿Es leakage?**

        **No.** Es el TNOH del mes **pasado** — un dato conocido antes de predecir.

        El leakage era `PORCENTAJE_TNOC` (r ≈ 0.93 con el target), que es del
        **mismo mes**. Esa la excluimos, junto con pernoctaciones, arribos y empleo.

        Al sacarlas, el ROC-AUC bajó de ~0.99 a 0.953.
        **Y ese es el punto: el 0.99 era mentira.**
        """)

    st.markdown("---")
    st.subheader("🔍 Predicción con explicación local")
    q1, q2, q3, q4 = st.columns(4)
    d_ = q1.selectbox("Departamento", DEPTOS, index=DEPTOS.index("CUSCO"), key="p2d")
    c_ = q2.selectbox("Clase", CLASES, index=CLASES.index("HOTEL") if "HOTEL" in CLASES else 0, key="p2c")
    k_ = q3.selectbox("Categoría", CATEGS,
                      index=CATEGS.index("3 ESTRELLAS") if "3 ESTRELLAS" in CATEGS else 0, key="p2k")
    m_ = q4.selectbox("Mes", list(MESES), format_func=lambda x: MESES[x], index=6, key="p2m")

    r, err = predecir(d_, c_, k_, m_, 2025)
    if err:
        st.error(err)
    else:
        x1, x2, x3 = st.columns(3)
        x1.metric("Predicción", r["prediccion"])
        x2.metric("Probabilidad", f"{r['probabilidad']:.1%}")
        x3.metric("TNOH estimado", f"{r['tnoh_estimado']:.1f}%")

        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=r["probabilidad"] * 100,
            title={"text": f"Probabilidad de alta ocupación · {d_} · {MESES[m_]}"},
            gauge={"axis": {"range": [0, 100]},
                   "bar": {"color": GRANATE},
                   "threshold": {"line": {"color": AZUL, "width": 3},
                                 "value": UMBRAL * 100}}))
        fig.update_layout(height=260)
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════
# PANEL 3 — PRONÓSTICO
# ══════════════════════════════════════════════════════════════
with p3:
    st.subheader("Serie temporal y pronóstico a 6 meses")

    var = st.radio("Serie", ["ARRIBOS", "TNOH_NACIONAL"], horizontal=True,
                   format_func=lambda v: "Arribos de turistas" if v == "ARRIBOS" else "Ocupación TNOH (%)")
    res = res_arr if var == "ARRIBOS" else res_tnoh

    a, b, c = st.columns(3)
    a.metric("Modelo ganador", res.iloc[0].Modelo)
    b.metric("MAPE", f"{res.iloc[0]['MAPE_%']:.2f}%", delta="meta: ≤ 10%", delta_color="off")
    c.metric("RMSE", f"{res.iloc[0].RMSE:,.2f}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=serie.FECHA, y=serie[var], name="Histórico",
                             line=dict(color=AZUL, width=1.6)))
    fig.add_trace(go.Scatter(x=pron.index, y=pron[var], name="Pronóstico 6 meses",
                             line=dict(color=GRANATE, width=2.5, dash="dash")))
    fig.add_vrect(x0="2020-03-01", x1="2021-12-01", fillcolor="grey", opacity=.12,
                  line_width=0, annotation_text="COVID")
    fig.update_layout(title=f"{var} — histórico y pronóstico", height=420)
    st.plotly_chart(fig, use_container_width=True)

    a, b = st.columns(2)
    with a:
        st.markdown("**Comparación de modelos**")
        st.dataframe(res.round(2), use_container_width=True, hide_index=True)
    with b:
        st.markdown("**Pronóstico de los próximos 6 meses**")
        st.dataframe(pron[[var]].round(1), use_container_width=True)

    st.info("**Decisión sobre el COVID:** entrenamos solo con datos **post-2022**. Probamos las tres "
            "estrategias (dummy, corte, changepoint) y el corte dio el mejor MAPE — la discontinuidad "
            "de 2020 rompe a cualquier modelo estacional que la incluya.\n\n"
            "**El hallazgo:** durante el confinamiento el TNOH bajó a 15%, no a 0 — sesgo de "
            "supervivencia (los hoteles cerrados salen del denominador). Los arribos sí colapsaron: **−91%**.")

    st.markdown("---")
    st.subheader("Serie por departamento")
    dsel = st.multiselect("Departamentos", DEPTOS, default=["CUSCO", "PUNO", "AREQUIPA"])
    if dsel:
        sd = serie_dep[serie_dep.DEPARTAMENTO.isin(dsel)]
        fig = px.line(sd, x="FECHA", y="TNOH", color="DEPARTAMENTO",
                      color_discrete_sequence=PALETA, title="TNOH mensual por departamento")
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════
# PANEL 4 — CRUD
# ══════════════════════════════════════════════════════════════
with p4:
    st.subheader("Nueva consulta (Create)")

    f1, f2, f3, f4, f5 = st.columns(5)
    cd = f1.selectbox("Departamento", DEPTOS, index=DEPTOS.index("CUSCO"), key="c_d")
    cc = f2.selectbox("Clase", CLASES, index=CLASES.index("HOTEL") if "HOTEL" in CLASES else 0, key="c_c")
    ck = f3.selectbox("Categoría", CATEGS,
                      index=CATEGS.index("3 ESTRELLAS") if "3 ESTRELLAS" in CATEGS else 0, key="c_k")
    cm_ = f4.selectbox("Mes", list(MESES), format_func=lambda x: MESES[x], index=6, key="c_m")
    ca = f5.number_input("Año", 2025, 2030, 2025, key="c_a")

    if st.button("🔮 Predecir y guardar", type="primary"):
        r, err = predecir(cd, cc, ck, cm_, ca)
        if err:
            st.error(err)
        else:
            crud("create", departamento=cd, clase=cc, categoria=ck, mes=cm_, anio=ca,
                 prediccion=r["prediccion"], probabilidad=round(r["probabilidad"], 4),
                 tnoh_estimado=round(r["tnoh_estimado"], 2))
            st.success(f"**{r['prediccion']}** — probabilidad {r['probabilidad']:.1%} · "
                       f"TNOH estimado {r['tnoh_estimado']:.1f}%  ·  consulta guardada ✅")

    st.markdown("---")
    st.subheader("Consultas guardadas (Read)")
    cons = leer_consultas()

    if cons.empty:
        st.info("Aún no hay consultas guardadas. Haz una predicción arriba.")
    else:
        vis = cons.copy()
        vis["mes"] = vis.mes.map(MESES)
        vis["probabilidad"] = (vis.probabilidad * 100).round(1).astype(str) + "%"
        st.dataframe(vis, use_container_width=True, hide_index=True)

        e1, e2 = st.columns(2)

        with e1:
            st.markdown("**Editar (Update)**")
            idu = st.selectbox("ID a editar", cons.id.tolist(), key="u_id")
            fila = cons[cons.id == idu].iloc[0]
            ud = st.selectbox("Departamento", DEPTOS, index=DEPTOS.index(fila.departamento), key="u_d")
            uc = st.selectbox("Clase", CLASES, index=CLASES.index(fila.clase), key="u_c")
            uk = st.selectbox("Categoría", CATEGS, index=CATEGS.index(fila.categoria), key="u_k")
            um = st.selectbox("Mes", list(MESES), format_func=lambda x: MESES[x],
                              index=int(fila.mes) - 1, key="u_m")
            ua = st.number_input("Año", 2025, 2030, int(fila.anio), key="u_a")

            if st.button("💾 Actualizar y re-predecir"):
                r, err = predecir(ud, uc, uk, um, ua)
                if err:
                    st.error(err)
                else:
                    crud("update", id=int(idu), departamento=ud, clase=uc, categoria=uk,
                         mes=um, anio=ua, prediccion=r["prediccion"],
                         probabilidad=round(r["probabilidad"], 4),
                         tnoh_estimado=round(r["tnoh_estimado"], 2))
                    st.success(f"Consulta #{idu} actualizada → **{r['prediccion']}** "
                               f"({r['probabilidad']:.1%})")
                    st.rerun()

        with e2:
            st.markdown("**Eliminar (Delete)**")
            idd = st.selectbox("ID a eliminar", cons.id.tolist(), key="d_id")
            st.dataframe(cons[cons.id == idd], use_container_width=True, hide_index=True)
            if st.button("🗑️ Eliminar", type="secondary"):
                crud("delete", id=int(idd))
                st.warning(f"Consulta #{idd} eliminada")
                st.rerun()

    if EN_CLOUD:
        st.caption("Persistencia: SQLite temporal · timestamp automático. En Streamlit Cloud el "
                   "almacenamiento es efímero: las consultas se conservan durante la sesión y se "
                   "reinician cuando la app se reinicia.")
    else:
        st.caption("Persistencia: SQLite local (`consultas.db`) · timestamp automático en cada operación.")
