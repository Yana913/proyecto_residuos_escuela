"""Aplicación interactiva: patrones de consumo de agua, electricidad y residuos en escuelas.

Ejecutar:  python -m streamlit run app.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import data_loader as dl
import modelos as ml

st.set_page_config(page_title="Patrones de recursos escolares", page_icon="🏫", layout="wide")

st.markdown(
    """
    <style>
    /* Botón de cada pestaña */
    [data-testid="stTabs"] [role="tab"] {
        height: auto;
        padding: 14px 20px;
    }
    /* Texto e icono */
    [data-testid="stTabs"] [role="tab"] p {
        font-size: 1.4rem;
        font-weight: 550;
    }
    /* Separación entre pestañas */
    [data-testid="stTabs"] [role="tablist"] {
        gap: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

ETQ = dl.ETIQUETAS


# --------------------------------------------------------------------------- #
# Datos
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Descargando datos públicos…")
def cargar_url(url: str) -> bytes:
    return dl.leer_url(url)


def obtener_datos() -> pd.DataFrame | None:
    st.sidebar.header("1 · Fuente de datos")
    fuente = st.sidebar.radio(
        "Origen",
        ["Datos de demostración", "Dataset público (URL)", "Subir mi archivo (CSV/Excel)"],
        help="La demostración es sintética y sirve para probar la app sin conexión.",
    )

    if fuente == "Datos de demostración":
        n = st.sidebar.slider("Número de escuelas simuladas", 100, 1500, 400, 50)
        st.sidebar.caption("⚠️ Datos sintéticos, no reales.")
        return dl.generar_demo(n)

    contenido, nombre = None, ""
    if fuente == "Dataset público (URL)":
        url = st.sidebar.text_input("URL del archivo (.xls/.xlsx/.csv)", dl.DEFAULT_URL)
        st.sidebar.caption(f"Dataset: Queensland state schools – utilities expenditure ([fuente]({dl.DATASET_PAGE})).")
        if st.sidebar.button("Descargar / recargar", type="primary") or st.session_state.get("url_ok") == url:
            try:
                contenido = cargar_url(url)
                nombre = url.split("?")[0].split("/")[-1]
                st.session_state["url_ok"] = url
            except Exception as e:  # noqa: BLE001
                st.sidebar.error(f"No se pudo descargar: {e}\n\nDescárgalo a mano y usa «Subir mi archivo».")
                st.session_state.pop("url_ok", None)
    else:
        archivo = st.sidebar.file_uploader("Archivo", type=["csv", "xls", "xlsx"])
        if archivo:
            contenido, nombre = archivo.getvalue(), archivo.name

    if contenido is None:
        return None

    hojas = dl.hojas_disponibles(contenido, nombre)
    hoja = st.sidebar.selectbox("Hoja", hojas) if len(hojas) > 1 else hojas[0]
    fila = st.sidebar.number_input("Fila del encabezado (0 = primera)", 0, 50, 0)
    try:
        crudo = dl.leer_tabla(contenido, nombre, None if hoja == "(csv)" else hoja, int(fila))
    except Exception as e:  # noqa: BLE001
        st.sidebar.error(f"No se pudo leer el archivo: {e}")
        return None

    with st.sidebar.expander("2 · Mapeo de columnas", expanded=True):
        sug = dl.sugerir_columnas(crudo)
        cols = list(crudo.columns)
        opcion = ["(ninguna)"] + cols

        def uno(etq, clave):
            ini = sug[clave][0] if sug[clave] else "(ninguna)"
            v = st.selectbox(etq, opcion, index=opcion.index(ini))
            return None if v == "(ninguna)" else v

        c_esc, c_grp = uno("Escuela", "escuela"), uno("Grupo/región (filtro)", "grupo")
        c_per, c_est = uno("Periodo/año", "periodo"), uno("N.º de estudiantes", "estudiantes")
        st.caption("Cada recurso puede sumar varias columnas (p. ej. agua + alcantarillado).")
        recursos = {r: st.multiselect(ETQ[r], cols, default=sug[r]) for r in dl.RECURSOS}

    df = dl.estandarizar(crudo, c_esc, recursos, c_grp, c_per, c_est)
    if not any(df[r].notna().any() for r in dl.RECURSOS):
        st.warning("Asigna al menos una columna a Electricidad, Agua o Residuos en la barra lateral.")
        return None
    return df


# --------------------------------------------------------------------------- #
# Interfaz
# --------------------------------------------------------------------------- #
st.title("🏫 Patrones de agua, electricidad y residuos en escuelas")
st.caption("Explora los datos, ajusta filtros y parámetros, y compara modelos de agrupamiento, regresión y clasificación.")

bruto = obtener_datos()
if bruto is None:
    st.info("👈 Elige una fuente de datos en la barra lateral para empezar (la demostración funciona sin conexión).")
    st.stop()

st.sidebar.header("3 · Limpieza y filtros")
bruto = dl.limpiar(
    bruto,
    st.sidebar.checkbox("Eliminar valores negativos", True),
    st.sidebar.checkbox("Eliminar filas sin datos de recursos", True),
)
disponibles = [r for r in dl.RECURSOS if bruto[r].notna().any()]
if not disponibles or bruto.empty:
    st.error("No quedan datos tras la limpieza.")
    st.stop()

df = bruto.copy()
grupos = sorted(df["grupo"].unique())
if len(grupos) > 1:
    sel = st.sidebar.multiselect("Grupo / región", grupos, default=grupos)
    df = df[df["grupo"].isin(sel)]
periodos = sorted(df["periodo"].unique())
if len(periodos) > 1:
    sel = st.sidebar.multiselect("Periodo", periodos, default=periodos)
    df = df[df["periodo"].isin(sel)]
for r in disponibles:
    lo, hi = float(bruto[r].min()), float(bruto[r].max())
    if lo < hi:
        a, b = st.sidebar.slider(f"{ETQ[r]}", lo, hi, (lo, hi))
        df = df[df[r].between(a, b)]
tiene_est = df["estudiantes"].notna().any()
if tiene_est:
    for r in disponibles:
        df[f"{r}_por_est"] = df[r] / df["estudiantes"].replace(0, np.nan)
buscar = st.sidebar.text_input("Buscar escuela")
if buscar:
    df = df[df["escuela"].str.contains(buscar, case=False, na=False)]

if len(df) < 20:
    st.warning(f"Solo quedan {len(df)} filas con estos filtros; los modelos necesitan al menos 20.")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Escuelas/filas", f"{len(df):,}", f"{len(df) - len(bruto):,} vs. sin filtrar" if len(df) != len(bruto) else None)
for col, r in zip((m2, m3, m4), disponibles + [None] * 3):
    if r:
        col.metric(f"{ETQ[r]} (mediana)", f"{df[r].median():,.0f}" if len(df) else "–")

tab_exp, tab_clu, tab_reg, tab_clf, tab_dat = st.tabs(
    ["📊 Exploración", "🧩 Agrupamiento", "📈 Regresión", "🎯 Clasificación", "🗂 Datos"]
)

# ------------------------------- Exploración -------------------------------- #
with tab_exp:
    c1, c2 = st.columns(2)
    with c1:
        r = st.selectbox("Distribución de", disponibles, format_func=ETQ.get, key="dist")
        escala = st.checkbox("Escala logarítmica", False, key="log_dist")
        fig = px.histogram(df, x=r, nbins=40, color="grupo" if df["grupo"].nunique() <= 8 else None, log_x=escala)
        fig.update_layout(height=380, legend_title_text="")
        st.plotly_chart(fig, width="stretch")
    with c2:
        if len(disponibles) >= 2:
            ex = st.selectbox("Eje X", disponibles, 0, format_func=ETQ.get, key="sx")
            ey = st.selectbox("Eje Y", disponibles, 1, format_func=ETQ.get, key="sy")
            fig = px.scatter(
                df, x=ex, y=ey, color="grupo" if df["grupo"].nunique() <= 8 else None,
                hover_name="escuela", trendline="ols" if st.checkbox("Línea de tendencia", True) else None,
                opacity=0.7,
            )
            fig.update_layout(height=380, legend_title_text="")
            st.plotly_chart(fig, width="stretch")
    if len(disponibles) >= 2:
        corr = df[disponibles + (["estudiantes"] if tiene_est else [])].corr()
        fig = px.imshow(corr.rename(columns=ETQ, index=ETQ), text_auto=".2f", zmin=-1, zmax=1,
                        color_continuous_scale="RdBu_r", title="Correlaciones")
        fig.update_layout(height=380)
        st.plotly_chart(fig, width="stretch")
    if df["periodo"].nunique() > 1:
        r = st.selectbox("Tendencia por periodo", disponibles, format_func=ETQ.get, key="trend")
        t = df.groupby("periodo")[r].median().reset_index()
        st.plotly_chart(px.line(t, x="periodo", y=r, markers=True, title=f"Mediana de {ETQ[r].lower()} por periodo"),
                        width="stretch")
    top_n = st.slider("Top de escuelas con mayor valor", 5, 30, 10)
    r = st.selectbox("Recurso del ranking", disponibles, format_func=ETQ.get, key="top")
    top = df.nlargest(top_n, r)[["escuela", "grupo", r]]
    st.plotly_chart(px.bar(top, x=r, y="escuela", orientation="h", color="grupo").update_layout(
        yaxis={"categoryorder": "total ascending"}, height=max(300, 28 * top_n)), width="stretch")

# ------------------------------- Agrupamiento ------------------------------- #
with tab_clu:
    st.subheader("K-Means: ¿qué perfiles de escuela existen?")
    base_vars = disponibles + (["estudiantes"] if tiene_est else [])
    if tiene_est:
        base_vars += [f"{r}_por_est" for r in disponibles]
    vars_c = st.multiselect("Variables", base_vars, default=disponibles, key="vars_c")
    a, b, c = st.columns(3)
    k = a.slider("Número de grupos (k)", 2, 10, 3)
    esc = b.selectbox("Escalado", ["Estándar (z-score)", "Min-Max"], key="esc_c")
    lg = c.checkbox("Transformación log(1+x)", True, help="Útil cuando hay escuelas con consumos muy altos.")
    datos_c = df[vars_c + ["escuela", "grupo"]].dropna() if vars_c else pd.DataFrame()
    if len(vars_c) < 2 or len(datos_c) <= k + 1:
        st.info("Selecciona al menos 2 variables y asegúrate de tener suficientes filas.")
    else:
        res = ml.agrupar(datos_c[vars_c], k, esc, lg)
        datos_c = datos_c.assign(cluster=[f"Grupo {i + 1}" for i in res.etiquetas])
        s1, s2, s3 = st.columns(3)
        s1.metric("Silueta (−1 a 1, más alto es mejor)", f"{res.silueta:.3f}")
        s2.metric("Inercia", f"{res.inercia:,.1f}")
        s3.metric("Varianza explicada PCA (2D)", f"{sum(res.varianza_pca):.0%}")
        g1, g2 = st.columns(2)
        pr = datos_c.assign(PC1=res.proyeccion[:, 0], PC2=res.proyeccion[:, 1])
        g1.plotly_chart(px.scatter(pr, x="PC1", y="PC2", color="cluster", hover_name="escuela",
                                   title="Grupos en el plano PCA").update_layout(height=420), width="stretch")
        if st.checkbox("Calcular curva del codo / silueta", False):
            curva = ml.curva_codo(datos_c[vars_c], 10, esc, lg)
            fig = go.Figure()
            fig.add_scatter(x=curva["k"], y=curva["silueta"], mode="lines+markers", name="Silueta")
            fig.update_layout(title="Silueta según k", xaxis_title="k", height=420)
            g2.plotly_chart(fig, width="stretch")
        else:
            g2.plotly_chart(px.box(datos_c.melt(id_vars="cluster", value_vars=vars_c), x="variable", y="value",
                                   color="cluster", log_y=lg, title="Distribución por grupo").update_layout(height=420),
                            width="stretch")
        st.markdown("**Perfil (mediana) de cada grupo**")
        perfil = res.centros_originales.copy()
        perfil.index = [f"Grupo {i + 1}" for i in perfil.index]
        perfil["n_escuelas"] = datos_c["cluster"].value_counts().reindex(perfil.index)
        st.dataframe(perfil.style.format("{:,.1f}"), width="stretch")

# -------------------------------- Regresión --------------------------------- #
with tab_reg:
    st.subheader("Regresión: predecir un recurso a partir de otras variables")
    objetivo = st.selectbox("Variable a predecir", disponibles, format_func=ETQ.get, key="obj_r")
    cand = [v for v in disponibles if v != objetivo] + (["estudiantes"] if tiene_est else [])
    feats = st.multiselect("Variables predictoras", cand, default=cand, key="f_r")
    a, b, c = st.columns(3)
    modelo = a.selectbox("Modelo", list(ml.MODELOS_REG), index=2)
    test = b.slider("% para prueba", 10, 50, 25, 5) / 100
    logy = c.checkbox("Predecir en escala log", False, help="Estabiliza la varianza en datos muy sesgados.")
    p: dict = {}
    if modelo == "Ridge":
        p["alpha"] = st.slider("alpha (regularización)", 0.01, 100.0, 1.0, key="alpha")
    if modelo in ("Random Forest", "Gradient Boosting"):
        q1, q2 = st.columns(2)
        p["n_estimators"] = q1.slider("Árboles", 50, 500, 200, 50, key="n_r")
        p["max_depth"] = q2.slider("Profundidad máx. (0 = sin límite)", 0, 20, 0, key="d_r")
    datos_r = df[feats + [objetivo]].dropna() if feats else pd.DataFrame()
    if not feats or len(datos_r) < 20:
        st.info("Selecciona variables predictoras y asegúrate de tener al menos 20 filas.")
    else:
        X, y = datos_r[feats], datos_r[objetivo]
        y_fit = np.log1p(y) if logy else y
        r = ml.entrenar_regresion(X, y_fit, modelo, p, test)
        yt, yp = (np.expm1(r.y_test), np.expm1(r.y_pred)) if logy else (r.y_test, r.y_pred)
        from sklearn.metrics import mean_absolute_error, r2_score
        k1, k2, k3 = st.columns(3)
        k1.metric("R² (prueba)", f"{r2_score(yt, yp):.3f}")
        k2.metric("Error absoluto medio", f"{mean_absolute_error(yt, yp):,.1f}")
        k3.metric("Filas entrenamiento / prueba", f"{r.n_train} / {r.n_test}")
        g1, g2 = st.columns(2)
        fig = px.scatter(x=yt, y=yp, labels={"x": "Real", "y": "Predicho"}, title="Real vs. predicho", opacity=0.7)
        mx = float(max(np.max(yt), np.max(yp)))
        fig.add_shape(type="line", x0=0, y0=0, x1=mx, y1=mx, line=dict(dash="dash", color="gray"))
        g1.plotly_chart(fig.update_layout(height=400), width="stretch")
        g2.plotly_chart(px.bar(r.importancias, x="importancia", y="variable", orientation="h",
                               title="Importancia de variables").update_layout(height=400), width="stretch")
        with st.expander("🔮 Simulador: ¿cuánto se esperaría para una escuela hipotética?"):
            vals = {}
            cols_s = st.columns(len(feats))
            for col, f in zip(cols_s, feats):
                vals[f] = col.number_input(ETQ.get(f, f.capitalize()), 0.0, float(X[f].max() * 3), float(X[f].median()),
                                           key=f"sim_{f}")
            pred = r.modelo.predict(pd.DataFrame([vals]))[0]
            pred = float(np.expm1(pred)) if logy else float(pred)
            st.success(f"{ETQ[objetivo]} esperado: **{pred:,.0f}**  (mediana real: {y.median():,.0f})")

# ------------------------------- Clasificación ------------------------------ #
with tab_clf:
    st.subheader("Clasificación: ¿es una escuela de alto consumo?")
    objetivo = st.selectbox("Recurso a clasificar", disponibles, format_func=ETQ.get, key="obj_c")
    cand = [v for v in disponibles if v != objetivo] + (["estudiantes"] if tiene_est else [])
    feats = st.multiselect("Variables predictoras", cand, default=cand, key="f_c")
    a, b, c = st.columns(3)
    pct = a.slider("«Alto consumo» = percentil ≥", 50, 95, 75, 5)
    modelo = b.selectbox("Modelo", list(ml.MODELOS_CLF), index=2, key="m_c")
    test = c.slider("% para prueba", 10, 50, 25, 5, key="t_c") / 100
    p = {}
    if modelo == "Regresión logística":
        p["C"] = st.slider("C (inverso de la regularización)", 0.01, 10.0, 1.0, key="C")
    else:
        q1, q2 = st.columns(2)
        p["max_depth"] = q1.slider("Profundidad máx. (0 = automática)", 0, 20, 0, key="d_c")
        if modelo == "Random Forest":
            p["n_estimators"] = q2.slider("Árboles", 50, 500, 200, 50, key="n_c")
    datos_k = df[feats + [objetivo]].dropna() if feats else pd.DataFrame()
    if not feats or len(datos_k) < 20:
        st.info("Selecciona variables predictoras y asegúrate de tener al menos 20 filas.")
    else:
        r = ml.entrenar_clasificacion(datos_k[feats], datos_k[objetivo], pct, modelo, p, test)
        k1, k2, k3 = st.columns(3)
        k1.metric("Exactitud", f"{r.exactitud:.1%}")
        k2.metric("F1 (clase «alto»)", f"{r.f1:.3f}")
        k3.metric("Umbral de «alto»", f"{r.umbral:,.0f}")
        g1, g2 = st.columns(2)
        fig = px.imshow(r.matriz, text_auto=True, x=["Normal", "Alto"], y=["Normal", "Alto"],
                        labels=dict(x="Predicho", y="Real"), color_continuous_scale="Blues", title="Matriz de confusión")
        g1.plotly_chart(fig.update_layout(height=400), width="stretch")
        g2.plotly_chart(px.bar(r.importancias, x="importancia", y="variable", orientation="h",
                               title="Importancia de variables").update_layout(height=400), width="stretch")
        st.caption(f"Entrenamiento: {r.n_train} · Prueba: {r.n_test}. Cambia el percentil para volver el problema más fácil o más difícil.")

# ---------------------------------- Datos ----------------------------------- #
with tab_dat:
    st.dataframe(df, width="stretch", height=450)
    st.download_button("⬇️ Descargar datos filtrados (CSV)", df.to_csv(index=False).encode("utf-8"),
                       "datos_filtrados.csv", "text/csv")
