
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(layout="wide")

# ---------- HEADER ----------
st.title("📊 Dashboard Ejecutivo: Optimización de Mezcla de Productos")

st.markdown("""
### Objetivo
Determinar la combinación óptima de productos que maximiza el margen con el menor riesgo.

### Modelo
Basado en Markowitz adaptado a PyMEs:
- Margen esperado
- Riesgo (volatilidad)
- Correlación
- Restricciones operativas
""")

# ---------- SIDEBAR ----------
st.sidebar.header("⚙️ Configuración")
n_sim = st.sidebar.slider("Simulaciones Monte Carlo", 1000, 50000, 10000)
presupuesto = st.sidebar.number_input("Presupuesto total", value=100000.0)
min_weight = st.sidebar.slider("Peso mínimo por producto", 0.0, 0.3, 0.0)
max_weight = st.sidebar.slider("Peso máximo por producto", 0.1, 1.0, 1.0)

uploaded_file = st.file_uploader("📂 Cargar archivo Excel", type=["xlsx"])

if uploaded_file is None:
    st.info("Cargue datos para iniciar el análisis")

else:
    try:
        df = pd.read_excel(uploaded_file)
        df = df.dropna()

        data = df.iloc[:,1:].apply(pd.to_numeric)

        mean_returns = data.mean()
        cov_matrix = data.cov()

        # ---------- KPIs ----------
        col1, col2 = st.columns(2)
        col1.subheader("📈 Margen esperado")
        col1.dataframe(mean_returns)

        col2.subheader("⚠️ Riesgo")
        col2.dataframe(data.std())

        # ---------- CORRELACION ----------
        st.subheader("🔗 Correlación")
        corr = data.corr()
        st.plotly_chart(px.imshow(corr, text_auto=True))

        # ---------- SIMULACION ----------
        results = []
        weights_list = []

        for _ in range(n_sim):
            weights = np.random.random(len(mean_returns))
            weights /= np.sum(weights)

            # RESTRICCIONES
            if (weights < min_weight).any() or (weights > max_weight).any():
                continue

            ret = np.dot(weights, mean_returns)
            risk = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
            sharpe = ret / risk if risk != 0 else 0

            results.append([ret, risk, sharpe])
            weights_list.append(weights)

        results = np.array(results)

        if len(results) == 0:
            st.error("No hay portafolios que cumplan las restricciones")
        else:
            best_idx = np.argmax(results[:,2])
            best_weights = weights_list[best_idx]
            best_return, best_risk, best_sharpe = results[best_idx]

            # ---------- DASHBOARD ----------
            st.subheader("🏆 Cartera óptima")
            c1, c2, c3 = st.columns(3)
            c1.metric("Margen", round(best_return,3))
            c2.metric("Riesgo", round(best_risk,3))
            c3.metric("Sharpe", round(best_sharpe,3))

            allocation = pd.Series(best_weights, index=mean_returns.index)
            allocation_amount = allocation * presupuesto

            st.subheader("📊 Asignación")
            st.dataframe(pd.DataFrame({'Peso': allocation, 'Monto': allocation_amount}))

            # Pie
            st.plotly_chart(px.pie(values=allocation, names=allocation.index, hole=0.4))

            # Eficiente
            fig = px.scatter(
                x=results[:,1], 
                y=results[:,0], 
                color=results[:,2],
                labels={'x':'Riesgo','y':'Margen'}
            )
            fig.add_scatter(x=[best_risk], y=[best_return], mode='markers', marker=dict(color='red', size=12))
            st.plotly_chart(fig)

    except Exception as e:
        st.error(f"Error: {e}")
