import streamlit as st
from pathlib import Path
from traffic_light import run_pipeline

st.title("Traffic Flow Prediction Dashboard")

st.markdown("Enter the traffic counts for the three movements (A->B, A->C, B->C).")

col1, col2, col3 = st.columns(3)
with col1:
    a_b = st.number_input("A->B", min_value=0, value=100)
with col2:
    a_c = st.number_input("A->C", min_value=0, value=80)
with col3:
    b_c = st.number_input("B->C", min_value=0, value=60)

if st.button("Run Prediction"):
    preds, G, fig = run_pipeline((int(a_b), int(a_c), int(b_c)))

    st.subheader("Predicted values (first 20)")
    for i, v in enumerate(preds[:20], start=1):
        st.write(f"t+{i}: {v:.2f} vehicles")

    st.pyplot(fig)

    st.subheader("Optimized Timings")
    for u, v, d in G.edges(data=True):
        st.write(f"{u}->{v}: traffic={d['traffic']}, green={d['optimized_time']} s")
