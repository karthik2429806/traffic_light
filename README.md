Project Title: Intelligent Traffic Flow Prediction and Signal Optimization

Introduction
------------
This project demonstrates a lightweight pipeline for predicting short-term traffic flows and producing an optimized traffic signal schedule for a small intersection. It combines simple vehicle counting (OpenCV), fast machine-learning forecasting (scikit-learn), graph-based phase mapping, and a small web UI (Streamlit and Gradio) to let users experiment with pointing numbers or live video input.
 
Abstract
--------
Efficient traffic signal timing requires accurate short-term flow forecasts and safe schedule generation. This project shows a pragmatic approach: use inexpensive computer vision for count estimation, a fast, small-footprint regression model to forecast flows, and simple optimization / heuristics to convert predicted flows into green-time allocations. The aim is to provide a reproducible playground for research and prototyping rather than a production-grade traffic controller.

Keywords
--------
Intelligent traffic flow, Traffic signal optimization, Short-term traffic forecasting, Vehicle counting, Real-time scheduling, Time-series forecasting, RandomForest regression, Multi-output forecasting, Background subtraction, Detector+Tracker (YOLO, DeepSORT), Proportional green allocation, Safety rules (min-green, all-red), Controller integration, Streamlit, Gradio, OpenCV, scikit-learn, pandas, numpy

Existing System (Typical Drawbacks)
----------------------------------
- Many existing intersections rely on fixed-time plans that do not adapt to short-term demand spikes.
- Research systems using deep learning and large detection/tracking models can be heavyweight to train and deploy, requiring GPUs and large datasets.
- Integration complexity: State-of-the-art detection/tracking, prediction, and controller APIs often require significant engineering to connect end-to-end.
- Safety and interlocking logic are often bespoke and require careful domain-specific validation before deployment.

Proposed System and Merits
--------------------------
Proposed system:
- Capture vehicle counts per movement with a lightweight OpenCV background-subtraction counter or an optional detector+tracker pipeline for better accuracy.
- Aggregate counts into time windows and use a compact scikit-learn model (RandomForest / MultiOutputRegressor) to forecast short-term flows.
- Map movements to a phase graph and compute a simple, interpretable green-time allocation per movement using proportional allocation and safety constraints.
- Offer interactive experimentation through Streamlit and Gradio frontends and a prototype live loop (`run_live.py`) to feed counts, apply safety rules, and optionally POST schedules to a controller endpoint.

Merits:
- Lightweight and easy to run on commodity hardware.
- Fast model retraining and inference — no heavy DL frameworks required by default.
- Modular: separate detector, predictor, optimizer, UI, and controller client components for easy replacement or upgrades.
- Includes safety hooks (minimum green time, all-red insertion) and a controller-client helper for prototyping integrations.

Hardware Requirements
---------------------
- Development/prototyping: any modern laptop/desktop (4+ cores, 8+ GB RAM).
- Optional: GPU for detector/tracker models (if you replace the simple OpenCV counter with a YOLO-based detector + DeepSORT tracker).

Software Requirements
---------------------
- Python 3.10+ (the project was tested with Python 3.13). Recommended interpreter: C:\Python313\python.exe
- Python packages (see `requirements.txt`): pandas, numpy, matplotlib, networkx, scikit-learn, opencv-python, streamlit, gradio
- Optional: YOLO/detector weights and DeepSORT for production-quality per-movement counts.

Functional Requirements (Main Methods / Components)
--------------------------------------------------
- Detector / Counter (`cv_count.py` / `detector_tracker.py`)
  - Capture frames from camera or video file, detect and count vehicles per frame, write counts to CSV.
  - Optional detector+tracker wrapper to plug in improved detectors (YOLO) and trackers (DeepSORT).

- Prediction Pipeline (`traffic_light.py`)
  - run_pipeline(points, window_seconds, predict_steps, flows_override)
    - Accepts user pointing numbers (or CSV path with aggregated flows) and returns:
      - timestamped predictions DataFrame
      - schedule DataFrame (per movement optimized green times)
      - Matplotlib Figure of predictions
  - create_sequences(data, seq_len)
  - build_graph_from_points(points)
  - aggregate_counts_csv(path, window_seconds)
  - apply_safety_rules(schedule_df, cycle, min_green, all_red)

- Live Runner (`run_live.py`)
  - Periodically runs detection, aggregates counts, calls `run_pipeline()`, applies safety rules, writes schedule CSV, and can POST the schedule to a controller API.

- Controller Client (`controller_client.py`)
  - post_schedule(schedule_df, url, token, dry_run)
  - Lightweight helper to POST JSON schedule payloads for prototyping controller integration.

- Frontends
  - Streamlit dashboard (`dashboard.py`) — form-based input for three movements and visualization.
  - Gradio app (`gradio_app.py`) — Blocks-based interactive UI that returns a plot and CSVs for download.

Non-Functional Requirements (Performance & Quality Improvements)
---------------------------------------------------------------
- Low latency: inference and schedule generation should take under a few seconds on commodity hardware.
- Robustness: the live runner must gracefully handle dropped frames, missing counts, and network errors when posting schedules.
- Accuracy: the CV counter should minimize false positives/negatives; consider detector+tracker for better per-movement association.
- Safety: scheduling must enforce minimum/maximum green times, inter-green clearance (all-red) intervals, and conflict-matrix interlocking.
- Maintainability: modular code structure so components can be upgraded independently.

System Architecture
-------------------
The system is intentionally modular. High-level architecture:

1. Data capture layer
   - `cv_count.py` (background subtraction) or detector+tracker
   - Produces time-stamped per-frame counts or detected tracks

2. Aggregation layer
   - Aggregates per-frame counts into fixed windows (e.g., 60s)
   - Produces a time series of flow values per movement

3. Prediction layer
   - `traffic_light.py` trains/uses a fast scikit-learn regressor (RandomForest / MultiOutputRegressor) to forecast short-term flows
   - Produces a timestamped predictions table

4. Optimization & safety
   - Converts predicted flows into green-time allocations using proportional rules
   - `apply_safety_rules()` ensures minimum green, scales to cycle time, and inserts all-red intervals

5. Output & integration
   - Writes a schedule CSV for local use
   - `controller_client.py` can POST schedules to an external controller API
   - `run_live.py` ties the capture -> aggregation -> predict -> post loop together for continuous operation

6. Presentation
   - Streamlit and Gradio frontends allow interactive experimentation and visualization

Typical data flow
-----------------
Camera/video -> Detector/Counter -> vehicle_counts.csv -> Aggregator -> time-windowed flows -> run_pipeline() -> predictions -> schedule -> (safety rules) -> controller POST / CSV output

Extensions & Next Steps
-----------------------
- Integrate a production-grade detector (e.g., YOLOv8) with DeepSORT for robust per-movement tracking.
- Replace the synthetic multi-output training with a properly trained multi-output model using historical per-movement data.
- Implement a controller-specific exporter (e.g., NTCIP/UTC-compatible JSON or XML) and robust authentication.
- Add system tests, unit tests, and Dockerization for easier deployment.

License & Attribution
---------------------
This demo is provided as-is for research and prototyping. Any external third-party models or code (YOLO, DeepSORT) retain their own licenses and must be used according to their terms.

Contact
-------
If you want help adapting this demo to your intersection, detector models, or controller API, share sample data or the controller API spec and I can help wire it up.
# Traffic Flow demo

This folder contains a small demo that predicts traffic flow and prints a toy
optimization of traffic light timings.

Files:

Run instructions (Windows PowerShell / VS Code terminal):

1. (Optional) Select the interpreter in VS Code: Command Palette -> "Python: Select Interpreter" -> choose `C:\Python313\python.exe` (or your preferred Python installation).
2. Install dependencies if needed:

```powershell
C:\Python313\python.exe -m pip install --user -r requirements.txt
```

3. Run the script:

```powershell
C:\Python313\python.exe "c:\Users\home\OneDrive\Pictures\karthik\mini project\traffic_light.py"
```

The script will save `traffic_flow.png` to the same folder and print optimized timings.

If you prefer to run via `python` directly in the integrated terminal, ensure the selected interpreter is the one you installed packages into.

Computer Vision vehicle counter (cv_count.py)
This project includes a simple OpenCV-based vehicle counting tool `cv_count.py`.
It writes per-frame counts to `vehicle_counts.csv` which you can feed into
`traffic_light.py` (or pre-process the CSV into time-windowed flow values).

Run example (camera 0):

```powershell
C:\Python313\python.exe "c:\Users\home\OneDrive\Pictures\karthik\mini project\cv_count.py" --source 0 --output vehicle_counts.csv
```

Run example (video file):

```powershell
C:\Python313\python.exe "c:\Users\home\OneDrive\Pictures\karthik\mini project\cv_count.py" --source "my_video.mp4" --output vehicle_counts.csv
```

Note: `cv_count.py` is a simple demo using background subtraction. For real
world deployments you should consider:


Dashboard (Streamlit)
---------------------
You can run a simple dashboard to enter pointing numbers and view predictions:

```powershell
# install streamlit if not already installed
C:\Python313\python.exe -m pip install --user streamlit

# run the dashboard
C:\Python313\python.exe -m streamlit run "c:\Users\home\OneDrive\Pictures\karthik\mini project\dashboard.py"
```

The dashboard will show an input form for the three movement counts and display the predictions and the generated plot.

Gradio frontend
---------------
A lightweight Gradio UI is included for quick interactive use (recommended).

Install the requirements (if not already):

```powershell
C:\Python313\python.exe -m pip install --user -r requirements.txt
```

Start the Gradio app (this will open a local URL in your browser):

```powershell
C:\Python313\python.exe "c:\Users\home\OneDrive\Pictures\karthik\mini project\gradio_app.py"
```

The Gradio UI accepts three numeric inputs (A->B, A->C, B->C) and returns:
- a prediction plot (PNG)
- a CSV of timestamped predictions
- a CSV of the generated signal schedule

Live runner and controller posting
----------------------------------
A prototype live loop `run_live.py` is provided that:
- captures counts via the detector/counter wrapper
- aggregates into a windowed flow estimate
- runs `run_pipeline()` to predict flows and build a schedule
- applies basic safety rules and writes an adjusted schedule CSV
- optionally POSTs the schedule to a controller endpoint

Example (dry-run, prints schedule instead of posting):

```powershell
C:\Python313\python.exe "c:\Users\home\OneDrive\Pictures\karthik\mini project\run_live.py" --source 0 --interval 60 --dry-run
```

Example (post to controller URL):

```powershell
C:\Python313\python.exe "c:\Users\home\OneDrive\Pictures\karthik\mini project\run_live.py" --source 0 --interval 60 --post-url "http://controller.local/api/schedule" --post-token "YOUR_TOKEN"
```

Notes
-----
- `cv_count.py` is a simple OpenCV background-subtraction demo; for robust per-movement counts consider a detector+tracker (YOLO/DeepSORT) integration.
- The controller client in `controller_client.py` is a lightweight helper; adapt the JSON payload or authentication to your controller's API.
- For production use you should harden `run_live.py` (retries, logging, auth, rate-limiting) and implement full safety/interlocking rules specific to your intersection.

