  # Traffic Flow Prediction and Optimization for SDG 11
# Single-file demo: Prediction + Optimization + Visualization

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor
import random
import argparse
from typing import List, Optional, Tuple
import os
import sys

# 1. Load Example Data (replace with METR-LA, PeMSD7, etc.)
# Simulate traffic flow data
np.random.seed(42)
time_steps = 200
traffic_flow = np.sin(np.linspace(0, 20, time_steps)) * 50 + 100 + np.random.randn(time_steps) * 5
df = pd.DataFrame({"flow": traffic_flow})

# 2. Data Preprocessing
scaler = MinMaxScaler()
df["flow_scaled"] = scaler.fit_transform(df[["flow"]])

# Prepare sequences for LSTM
def create_sequences(data, seq_len=10):
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i:i+seq_len])
        y.append(data[i+seq_len])
    return np.array(X), np.array(y)

X, y = create_sequences(df["flow_scaled"].values)
X = X.reshape((X.shape[0], X.shape[1], 1))

# 3. Model: use a scikit-learn regressor instead of TensorFlow LSTM
# Reshape sequences for scikit-learn (samples, features)
X2 = X.reshape((X.shape[0], X.shape[1]))

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X2, y.ravel())

# Predict
pred_scaled = model.predict(X2).reshape(-1, 1)
pred = scaler.inverse_transform(pred_scaled)

# 4. Optimization: Traffic Signal Timing (toy example with NetworkX)
def build_graph_from_points(points: Tuple[int, int, int]) -> nx.DiGraph:
    """Build the directed graph G from explicit traffic point values.

    points: tuple of three integers: (A->B, A->C, B->C)
    """
    G = nx.DiGraph()
    G.add_edges_from([("A", "B", {"traffic": int(points[0])}),
                      ("B", "C", {"traffic": int(points[2])}),
                      ("A", "C", {"traffic": int(points[1])})])

    # Simple heuristic: reduce weight on high-traffic edges
    for u, v, d in G.edges(data=True):
        d["optimized_time"] = max(10, 100 - d["traffic"] // 2)
    return G

# 5. Evaluation
mae = mean_absolute_error(df["flow"].iloc[10:], pred.flatten())
rmse = np.sqrt(mean_squared_error(df["flow"].iloc[10:], pred.flatten()))

# 6. Visualization & Terminal output
pred_series = pred.flatten()


def run_pipeline(points: Optional[Tuple[int, int, int]] = None):
    """Run the main pipeline using the computed `pred_series` and provided points.

    If points is None the function will prompt the user to enter them.
    Returns the prediction series and the graph with optimized times.
    """
    global pred_series, df, mae, rmse

    if points is None:
        # interactive prompt
        print("Enter traffic point counts for the three movements (A->B, A->C, B->C)")
        a_b = int(input("A->B: ").strip())
        a_c = int(input("A->C: ").strip())
        b_c = int(input("B->C: ").strip())
        points = (a_b, a_c, b_c)

    G = build_graph_from_points(points)

    # Map user points to a recent observed flow and recompute predictions.
    # Simple mapping: assume the sum of points correlates with total flow.
    flows = df["flow"].values.astype(float)
    mean_flow = float(np.mean(flows))
    # reference sum (a heuristic): 260 (typical example 120+80+60)
    ref_sum = 260.0
    sum_points = float(points[0] + points[1] + points[2])
    factor = sum_points / ref_sum
    # New last observed flow is scaled by this factor around mean
    last_flow = max(0.0, mean_flow * factor)

    # Create new series by appending last_flow to historical flows
    flows_adj = np.concatenate([flows, [last_flow]])

    # Re-train a fresh model on the adjusted series (small and fast)
    scaler2 = MinMaxScaler()
    scaled = scaler2.fit_transform(flows_adj.reshape(-1, 1)).flatten()

    seq_len = 10
    X, y = create_sequences(scaled, seq_len=seq_len)
    X = X.reshape((X.shape[0], X.shape[1]))
    model2 = RandomForestRegressor(n_estimators=100, random_state=42)
    model2.fit(X, y)

    # iterative multi-step prediction (predict next 20 steps)
    predict_steps = 20
    history = list(scaled[-seq_len:])
    preds_scaled = []
    for _ in range(predict_steps):
        x_in = np.array(history[-seq_len:]).reshape(1, -1)
        next_scaled = float(model2.predict(x_in)[0])
        preds_scaled.append(next_scaled)
        history.append(next_scaled)

    preds = scaler2.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).flatten()

    # Print predictions to terminal
    print("\nPredicted values (first 20 shown):")
    for i, val in enumerate(preds[:20], start=1):
        print(f"  t+{i:3d}: {val:.2f} vehicles")

    # Plot historical and predicted flows (return Figure for dashboard)
    fig = plt.figure(figsize=(10, 4))
    ax = fig.add_subplot(1, 1, 1)
    hist_x = np.arange(len(flows_adj))
    ax.plot(hist_x[:-1], flows_adj[:-1], label="Actual Flow")
    pred_x = np.arange(len(flows_adj) - 1, len(flows_adj) - 1 + len(preds))
    ax.plot(pred_x, preds, label="Predicted Flow", linestyle='--')
    ax.axvline(len(flows_adj) - 1 - 0.5, color='gray', linestyle=':')
    ax.legend()
    ax.set_title(f"Traffic Flow Prediction (MAE={mae:.2f}, RMSE={rmse:.2f})")
    ax.set_xlabel('time step')
    ax.set_ylabel('vehicles')
    fig.tight_layout()

    # Show plot in CLI, but do not rely on saved PNG
    try:
        plt.show()
    except Exception:
        pass

    print("\nOptimized Traffic Light Timings:")
    for u, v, d in G.edges(data=True):
        print(f"Road {u}->{v}: Traffic={d['traffic']}, Optimized Green Time={d['optimized_time']} sec")

    return preds, G, fig


def parse_cli_and_run():
    p = argparse.ArgumentParser()
    p.add_argument("--points", help="comma-separated point values A->B,A->C,B->C", default=None)
    p.add_argument("-d", "--dashboard", action="store_true", help="print the command to run the Streamlit dashboard")
    args = p.parse_args()

    points = None
    if args.points:
        parts = [int(x) for x in args.points.split(",")]
        if len(parts) != 3:
            raise SystemExit("--points must be three comma-separated integers")
        points = tuple(parts)

    if args.dashboard:
        # Print out how to run the Streamlit dashboard (do not auto-launch)
        cmd = f"{sys.executable} -m streamlit run \"{os.path.join(os.path.dirname(__file__), 'dashboard.py')}\""
        print("To run the interactive dashboard, execute:\n\n  " + cmd + "\n")
        return

    run_pipeline(points)

if __name__ == '__main__':
    parse_cli_and_run()