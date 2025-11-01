"""Gradio frontend for the traffic flow pipeline.

This module lazily imports gradio so importing this file won't fail if gradio
isn't installed. It exposes create_interface() and a small CLI to run the app.

The UI accepts three numeric inputs for the three movements and optional
window/predict_steps. It returns a PNG plot and two CSV strings (predictions,
schedule) for download.
"""
from typing import Tuple, Optional
import io
import base64
import pandas as pd
import matplotlib.pyplot as plt


def _import_gradio():
    try:
        import gradio as gr
        return gr
    except Exception as e:
        raise ImportError("gradio is not installed. Install with: pip install gradio") from e


def _plot_to_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches='tight')
    buf.seek(0)
    return buf.read()


def predict_and_package(a_b: int, a_c: int, b_c: int, window: int = 60, predict_steps: int = 20):
    """Wrapper that calls the pipeline and returns (png_bytes, preds_csv, sched_csv).

    Returns:
      - PNG image bytes for display
      - CSV string for predictions
      - CSV string for schedule
    """
    from traffic_light import run_pipeline

    points = (int(a_b), int(a_c), int(b_c))
    preds_df, schedule_df, fig = run_pipeline(points)

    # Convert plot to PNG bytes
    png = _plot_to_png(fig)

    # CSV exports
    preds_csv = preds_df.to_csv(index=False)
    sched_csv = schedule_df.to_csv(index=False)

    return png, preds_csv, sched_csv


def create_interface():
    gr = _import_gradio()

    inputs = [
        gr.Number(label="A->B (vehicles)", value=120),
        gr.Number(label="A->C (vehicles)", value=80),
        gr.Number(label="B->C (vehicles)", value=60),
    ]

    output_img = gr.Image(type="pil", label="Prediction Plot")
    output_preds = gr.File(label="Predictions CSV")
    output_sched = gr.File(label="Schedule CSV")

    def wrapper(a_b, a_c, b_c):
        png, preds_csv, sched_csv = predict_and_package(a_b, a_c, b_c)
        # gradio File outputs require a file-like object or path; use bytes -> io.BytesIO
        import io
        return (io.BytesIO(png), io.StringIO(preds_csv), io.StringIO(sched_csv))

    iface = gr.Interface(fn=wrapper,
                         inputs=inputs,
                         outputs=[output_img, output_preds, output_sched],
                         title="Traffic Flow Predictor",
                         description="Enter counts for three movements and get predicted flows and an optimized schedule.")
    return iface


if __name__ == '__main__':
    gr = _import_gradio()
    iface = create_interface()
    iface.launch()
"""Gradio frontend for the traffic_light pipeline.

This module lazily imports gradio so importing the file won't fail if gradio
isn't installed. It exposes create_interface() and a __main__ block to run
the server.

Usage:
    python gradio_app.py  # starts a local Gradio server
"""
from typing import Tuple
import io
import pandas as pd
import matplotlib.pyplot as plt


def _safe_import_gradio():
    try:
        import gradio as gr
        return gr
    except Exception as e:
        raise ImportError("gradio is not installed. Install with: pip install gradio") from e


def _run_pipeline_and_return(points_tuple: Tuple[int, int, int], window: int = 60, predict_steps: int = 20):
    """Wrapper to call run_pipeline and convert results to gradio-friendly outputs.

    Returns: (pred_table_csv, schedule_table_csv, plot_image_bytes)
    """
    # Local import to avoid hard dependency at module import time
    from traffic_light import run_pipeline

    preds, G, fig = run_pipeline(points_tuple)

    # Prepare CSVs
    preds_df = pd.DataFrame({'prediction': preds})
    schedule = []
    for u, v, d in G.edges(data=True):
        schedule.append({'movement': f"{u}->{v}", 'optimized_green': d.get('optimized_time', None)})
    schedule_df = pd.DataFrame(schedule)

    preds_csv = preds_df.to_csv(index=False)
    sched_csv = schedule_df.to_csv(index=False)

    # Convert matplotlib figure to PNG bytes
    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    buf.seek(0)
    img_bytes = buf.read()

    return preds_csv, sched_csv, img_bytes


def create_interface():
    gr = _safe_import_gradio()

    with gr.Blocks() as demo:
        gr.Markdown("# Traffic Flow Prediction and Signal Optimization")
        with gr.Row():
            a_b = gr.Number(value=120, label='A->B (vehicles)')
            a_c = gr.Number(value=80, label='A->C (vehicles)')
            b_c = gr.Number(value=60, label='B->C (vehicles)')
        with gr.Row():
            window = gr.Number(value=60, label='Window seconds')
            steps = gr.Number(value=20, label='Prediction steps')

        run_btn = gr.Button('Run Prediction')

        preds_out = gr.File(label='Predictions CSV')
        sched_out = gr.File(label='Schedule CSV')
        plot_out = gr.Image(type='bytes', label='Prediction Plot')

        def _on_run(a_b, a_c, b_c, window, steps):
            pts = (int(a_b), int(a_c), int(b_c))
            preds_csv, sched_csv, img_bytes = _run_pipeline_and_return(pts, int(window), int(steps))
            # Return raw bytes as temporary files for gr.File — gradio accepts file-like by returning a tuple (name, bytes)
            return (('predictions.csv', preds_csv.encode('utf-8')), ('schedule.csv', sched_csv.encode('utf-8')), img_bytes)

        run_btn.click(_on_run, inputs=[a_b, a_c, b_c, window, steps], outputs=[preds_out, sched_out, plot_out])

    return demo


if __name__ == '__main__':
    gr = _safe_import_gradio()
    iface = create_interface()
    iface.launch()
