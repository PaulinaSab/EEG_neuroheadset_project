"""Simple Shiny for Python GUI mounted on the FastAPI REST server."""

import io
from typing import Any

import httpx
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from shiny import App, reactive, render, ui  # noqa: E402

MODEL_BUTTONS = [
    ("logreg", "Logistic Regression"),
    ("svm", "SVM"),
    ("knn", "k-NN"),
    ("tree", "Decision Tree"),
    ("rf", "Random Forest"),
    ("hgb", "Gradient Boosting"),
]

SAMPLE_BUTTONS = [
    ("btn_open", "sample_open_1s", "Eyes Open"),
    ("btn_closed", "sample_closed_1s", "Eyes Closed"),
    ("btn_test", "test_data", "Test"),
]


def _plot_14ch(
    signal_map: dict[str, list[float]],
    time_sec: list[float],
    channels: list[str],
):
    """Plot all 14 EEG channels median-centered, clipped to +/-60 uV, and vertically offset."""
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=110)
    t = np.asarray(time_sec, dtype=float)

    for i, ch in enumerate(channels):
        vals = np.asarray(signal_map[ch], dtype=float)
        centered = np.clip(vals - np.median(vals), -60.0, 60.0)
        ax.plot(t, centered - i * 120.0, linewidth=0.75, color="#1e293b")

    ax.set_yticks([-i * 120.0 for i in range(len(channels))])
    ax.set_yticklabels(channels, fontsize=9)
    ax.set_xlim(float(t[0]), float(t[-1]))
    ax.set_xlabel("Time (s)")
    ax.grid(axis="x", color="#e2e8f0", linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def _plot_predictions(
    pred_data: dict[str, Any],
    duration_sec: float | None = None,
    true_closed_intervals: list[list[float]] | None = None,
    show_overlay: bool = True,
):
    """Plot predicted P(closed) over time with Youden threshold and optional ground-truth overlay."""
    preds = pred_data["predictions"]
    threshold = float(pred_data["threshold"])
    x_mid = np.array([(p["start_sec"] + p["end_sec"]) / 2.0 for p in preds], dtype=float)
    y_prob = np.array([p["probability_closed"] for p in preds], dtype=float)
    x_max = float(duration_sec) if duration_sec is not None else float(preds[-1]["end_sec"])

    fig, ax = plt.subplots(figsize=(11, 3.6), dpi=110)

    if show_overlay and true_closed_intervals:
        for idx, (x0, x1) in enumerate(true_closed_intervals):
            ax.axvspan(
                x0,
                x1,
                color="#ea580c",
                alpha=0.20,
                label="Actual Eyes Closed" if idx == 0 else None,
            )

    ax.plot(x_mid, y_prob, color="#2563eb", linewidth=1.8, zorder=3, label="P(closed)")
    open_mask = np.array([p["predicted_class"] == 0 for p in preds])
    closed_mask = ~open_mask
    if open_mask.any():
        ax.scatter(
            x_mid[open_mask],
            y_prob[open_mask],
            color="#0d9488",
            s=34,
            zorder=4,
            label="Open",
        )
    if closed_mask.any():
        ax.scatter(
            x_mid[closed_mask],
            y_prob[closed_mask],
            color="#ea580c",
            s=34,
            zorder=4,
            label="Closed",
        )

    ax.axhline(
        threshold,
        color="#0f172a",
        linestyle="--",
        linewidth=1.5,
        zorder=2,
        label=f"Threshold ({threshold:.3f})",
    )

    ax.set_xlim(0.0, x_max)
    ax.set_ylim(0.0, 1.03)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("P(closed)")
    ax.grid(True, color="#e2e8f0", linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", ncol=5, fontsize=8, frameon=True)
    fig.tight_layout()
    return fig


def _build_single_prediction_ui(res: dict[str, Any]) -> ui.Tag:
    """Render the single-window verdict card and threshold probability bar."""
    win = res["predictions"][0]
    threshold = float(res["threshold"])
    p_closed = float(win["probability_closed"])
    p_open = float(win["probability_open"])
    is_closed = win["predicted_class"] == 1

    badge_bg = "#ffedd5" if is_closed else "#ccfbf1"
    badge_fg = "#9a3412" if is_closed else "#115e59"
    badge_border = "#fdba74" if is_closed else "#5eead4"
    fill_color = "#ea580c" if is_closed else "#0d9488"
    verdict_text = "EYES CLOSED" if is_closed else "EYES OPEN"
    rule_text = (
        f"{p_closed:.3f} >= {threshold:.3f} -> Eyes Closed"
        if is_closed
        else f"{p_closed:.3f} < {threshold:.3f} -> Eyes Open"
    )

    return ui.div(
        ui.p(
            f"{res['model_title']} · Threshold = {threshold:.3f}",
            class_="text-muted small mb-2",
        ),
        ui.div(
            ui.div(
                ui.div("Predicted State", class_="text-muted small"),
                ui.span(
                    verdict_text,
                    style=(
                        f"display:inline-block;padding:8px 16px;border-radius:8px;"
                        f"font-size:1.2rem;font-weight:700;background:{badge_bg};"
                        f"color:{badge_fg};border:1px solid {badge_border};"
                    ),
                ),
            ),
            ui.div(
                ui.div("P(closed)", class_="text-muted small"),
                ui.div(f"{p_closed * 100:.1f}%", style="font-size:1.35rem;font-weight:700;"),
                ui.div(f"P(open) = {p_open * 100:.1f}%", class_="text-muted small"),
            ),
            ui.div(
                ui.div("Youden Threshold", class_="text-muted small"),
                ui.div(
                    f"{threshold * 100:.1f}% ({threshold:.3f})",
                    style="font-size:1.35rem;font-weight:700;",
                ),
                ui.div(rule_text, class_="text-muted small"),
            ),
            style=(
                "display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));"
                "gap:14px;padding:14px;border:1px solid #dee2e6;border-radius:8px;"
                "background:#f8f9fa;margin-bottom:22px;"
            ),
        ),
        ui.div(
            ui.div(
                ui.div(
                    style=(
                        f"width:{p_closed * 100:.2f}%;height:100%;border-radius:999px;"
                        f"background:{fill_color};"
                    )
                ),
                ui.div(
                    ui.span(
                        f"Threshold: {threshold:.3f}",
                        style=(
                            "position:absolute;top:-24px;transform:translateX(-50%);"
                            "background:#0f172a;color:#fff;font-size:11px;font-weight:600;"
                            "padding:2px 6px;border-radius:4px;white-space:nowrap;"
                        ),
                    ),
                    style=(
                        f"position:absolute;left:{threshold * 100:.2f}%;top:-6px;bottom:-6px;"
                        "width:3px;background:#0f172a;"
                    ),
                ),
                style=(
                    "position:relative;height:24px;background:#e2e8f0;border-radius:999px;"
                ),
            ),
            ui.div(
                ui.span("0% (Open)"),
                ui.span("50%"),
                ui.span("100% (Closed)"),
                class_="d-flex justify-content-between text-muted small mt-1",
            ),
            style="padding:14px 6px 4px;",
        ),
    )


def _build_multi_summary_ui(res: dict[str, Any]) -> ui.Tag:
    """Render summary metrics for multi-window predictions."""
    summary = res["summary"]
    metrics = res.get("evaluation_metrics")
    threshold = float(res["threshold"])
    is_closed = summary["predicted_class"] == 1
    state_color = "#ea580c" if is_closed else "#0d9488"
    state_label = "EYES CLOSED" if is_closed else "EYES OPEN"

    cards = [
        ("Overall State", state_label, state_color),
        ("Mean P(closed)", f"{summary['mean_probability_closed'] * 100:.1f}%", "#162032"),
        ("Threshold", f"{threshold:.3f}", "#162032"),
        ("Precision", f"{metrics['precision']:.3f}" if metrics else "N/A", "#162032"),
        ("Accuracy", f"{metrics['accuracy']:.3f}" if metrics else "N/A", "#162032"),
        ("F1-score", f"{metrics['f1_score']:.3f}" if metrics else "N/A", "#162032"),
        ("Kappa", f"{metrics['kappa']:.3f}" if metrics else "N/A", "#162032"),
    ]

    return ui.div(
        ui.p(
            f"{res['model_title']} · Threshold = {threshold:.3f} · {res['n_windows']} windows",
            class_="text-muted small mb-2",
        ),
        ui.div(
            *[
                ui.div(
                    ui.div(title, class_="text-muted small"),
                    ui.div(val, style=f"font-size:1.15rem;font-weight:700;color:{color};"),
                    class_="p-2 border rounded bg-light",
                )
                for title, val, color in cards
            ],
            style=(
                "display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));"
                "gap:10px;margin-bottom:14px;"
            ),
        ),
    )


def create_shiny_app(api_app: Any) -> App:
    """Build the Shiny ASGI app backed internally by the FastAPI REST endpoints."""

    app_ui = ui.page_fluid(
        ui.tags.style(
            """
            body { background-color: #f8f9fa; }
            .eeg-wrap { max-width: 1100px; margin: 20px auto 40px; }
            .eeg-card { background: #fff; border: 1px solid #dee2e6; border-radius: 8px; padding: 16px 20px; margin-bottom: 16px; }
            .eeg-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; }
            .sample-btns { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
            .model-btns { display: flex; flex-wrap: wrap; gap: 8px; }
            """
        ),
        ui.div(
            ui.div(
                ui.div(
                    ui.h3("EEG Eyes Open / Closed Detection", class_="mb-0"),
                    ui.span("128 raw rows = 1 second = 1 observation window", class_="text-muted small"),
                ),
                ui.a("Swagger /docs", href="/docs", target="_blank", class_="btn btn-sm btn-outline-primary"),
                class_="eeg-header",
            ),
            ui.div(
                ui.h5("1. Data", class_="mb-3"),
                ui.div(
                    ui.div(
                        ui.input_file("csv_file", "Upload CSV", accept=[".csv"]),
                        style="min-width: 260px;",
                    ),
                    ui.div(
                        ui.div("Or load saved data:", class_="form-label small text-muted mb-1"),
                        ui.div(
                            *[
                                ui.input_action_button(btn_id, label, class_="btn-outline-secondary")
                                for btn_id, _sid, label in SAMPLE_BUTTONS
                            ],
                            class_="sample-btns",
                        ),
                    ),
                    style="display:flex;flex-wrap:wrap;gap:20px;align-items:flex-start;",
                ),
                ui.output_ui("data_status"),
                class_="eeg-card",
            ),
            ui.output_ui("signals_section"),
            ui.output_ui("model_section"),
            ui.output_ui("prediction_section"),
            class_="eeg-wrap",
        ),
        title="EEG Eyes Open / Closed Detection",
    )

    def server(input, output, session):
        active_source: reactive.Value[dict[str, Any] | None] = reactive.Value(None)
        selected_model: reactive.Value[str] = reactive.Value("svm")
        preprocess_data: reactive.Value[dict[str, Any] | None] = reactive.Value(None)
        prediction_data: reactive.Value[dict[str, Any] | None] = reactive.Value(None)
        error_msg: reactive.Value[str | None] = reactive.Value(None)

        async def _call_api(method: str, path: str, **kwargs) -> dict[str, Any]:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=api_app),
                base_url="http://api",
            ) as client:
                resp = await client.request(method, path, **kwargs)
            data = resp.json() if resp.content else {}
            if resp.status_code >= 400:
                raise ValueError(data.get("detail", f"Request failed ({resp.status_code})"))
            return data

        async def _run_prediction(source: dict[str, Any], model_name: str) -> None:
            if source["type"] == "sample":
                res = await _call_api(
                    "POST",
                    f"/api/predict/sample/{source['sample_id']}",
                    params={"model_name": model_name},
                )
            else:
                res = await _call_api(
                    "POST",
                    "/api/predict/csv",
                    files={"file": (source["filename"], source["bytes"], "text/csv")},
                    data={"model_name": model_name},
                )
            prediction_data.set(res)

        async def _load_source(source: dict[str, Any]) -> None:
            error_msg.set(None)
            try:
                if source["type"] == "sample":
                    prep = await _call_api("POST", f"/api/preprocess/sample/{source['sample_id']}")
                else:
                    prep = await _call_api(
                        "POST",
                        "/api/preprocess/csv",
                        files={"file": (source["filename"], source["bytes"], "text/csv")},
                    )
                active_source.set(source)
                preprocess_data.set(prep)
                await _run_prediction(source, selected_model.get())
            except Exception as exc:
                error_msg.set(str(exc))

        for btn_id, sample_id, label in SAMPLE_BUTTONS:
            def _make_sample_handler(b_id: str, s_id: str, lbl: str):
                @reactive.effect
                @reactive.event(getattr(input, b_id))
                async def _on_sample():
                    await _load_source({"type": "sample", "sample_id": s_id, "label": lbl})

            _make_sample_handler(btn_id, sample_id, label)

        @reactive.effect
        @reactive.event(input.csv_file)
        async def _on_upload():
            files = input.csv_file()
            if not files:
                return
            file_info = files[0]
            with open(file_info["datapath"], "rb") as f:
                raw_bytes = f.read()
            await _load_source(
                {
                    "type": "csv",
                    "filename": file_info["name"],
                    "bytes": raw_bytes,
                    "label": file_info["name"],
                }
            )

        for model_key, _label in MODEL_BUTTONS:
            def _make_model_handler(m_key: str):
                @reactive.effect
                @reactive.event(getattr(input, f"model_{m_key}"))
                async def _on_model():
                    selected_model.set(m_key)
                    src = active_source.get()
                    if src is None:
                        return
                    error_msg.set(None)
                    try:
                        await _run_prediction(src, m_key)
                    except Exception as exc:
                        error_msg.set(str(exc))

            _make_model_handler(model_key)

        @render.ui
        def data_status():
            err = error_msg.get()
            if err:
                return ui.div(err, class_="alert alert-danger mt-3 mb-0 py-2")
            return ui.div()

        @render.ui
        def signals_section():
            if preprocess_data.get() is None:
                return ui.div()
            return ui.div(
                ui.h5("2. 14-Channel Signals", class_="mb-3"),
                ui.h6("Before Processing", class_="text-muted"),
                ui.output_plot("raw_plot", height="420px"),
                ui.h6("After Processing", class_="text-muted mt-3"),
                ui.output_plot("processed_plot", height="420px"),
                class_="eeg-card",
            )

        @render.plot
        def raw_plot():
            prep = preprocess_data.get()
            if prep is None:
                return None
            return _plot_14ch(prep["raw_signals"], prep["time_sec"], prep["channels"])

        @render.plot
        def processed_plot():
            prep = preprocess_data.get()
            if prep is None:
                return None
            return _plot_14ch(prep["processed_signals"], prep["time_sec"], prep["channels"])

        @render.ui
        def model_section():
            if preprocess_data.get() is None:
                return ui.div()
            current = selected_model.get()
            buttons = [
                ui.input_action_button(
                    f"model_{m_key}",
                    m_label,
                    class_="btn-primary" if m_key == current else "btn-outline-secondary",
                )
                for m_key, m_label in MODEL_BUTTONS
            ]
            return ui.div(
                ui.h5("3. Model", class_="mb-3"),
                ui.div(*buttons, class_="model-btns"),
                class_="eeg-card",
            )

        @render.ui
        def prediction_section():
            res = prediction_data.get()
            if res is None:
                return ui.div()

            if res["n_windows"] == 1:
                body = _build_single_prediction_ui(res)
            else:
                prep = preprocess_data.get()
                has_gt = bool(prep and prep.get("has_ground_truth"))
                controls = [
                    ui.input_checkbox(
                        "show_closed_overlay",
                        "Overlay actual Eyes Closed regions",
                        value=True,
                    )
                    if has_gt
                    else ui.div(),
                    ui.download_button(
                        "download_csv",
                        "Download Predictions CSV",
                        class_="btn-sm btn-outline-secondary",
                    ),
                ]
                body = ui.div(
                    _build_multi_summary_ui(res),
                    ui.div(
                        *controls,
                        class_="d-flex flex-wrap justify-content-between align-items-center mb-2",
                    ),
                    ui.output_plot("prediction_plot", height="340px"),
                    ui.div(
                        ui.output_table("prediction_table"),
                        style="max-height:300px;overflow-y:auto;margin-top:12px;",
                    ),
                )

            return ui.div(
                ui.h5("4. Prediction", class_="mb-3"),
                body,
                class_="eeg-card",
            )

        @render.plot
        def prediction_plot():
            res = prediction_data.get()
            prep = preprocess_data.get()
            if res is None or res["n_windows"] <= 1:
                return None
            duration = prep["duration_sec"] if prep else None
            has_gt = bool(prep and prep.get("has_ground_truth"))
            true_intervals = prep.get("true_closed_intervals", []) if prep else []
            show_overlay = bool(input.show_closed_overlay()) if has_gt else False
            return _plot_predictions(
                res,
                duration_sec=duration,
                true_closed_intervals=true_intervals,
                show_overlay=show_overlay,
            )

        @render.table
        def prediction_table():
            res = prediction_data.get()
            if res is None or res["n_windows"] <= 1:
                return pd.DataFrame()
            threshold = float(res["threshold"])
            rows = [
                {
                    "Window": p["window_index"],
                    "Time (s)": f"{p['start_sec']:.2f} - {p['end_sec']:.2f}",
                    "P(open)": f"{p['probability_open']:.3f}",
                    "P(closed)": f"{p['probability_closed']:.3f}",
                    "Threshold": f"{threshold:.3f}",
                    "Prediction": p["predicted_label"].upper(),
                }
                for p in res["predictions"]
            ]
            return pd.DataFrame(rows)

        @render.download_button(
            filename=lambda: (
                f"{prediction_data.get()['model']}_predictions.csv"
                if prediction_data.get()
                else "predictions.csv"
            )
        )
        def download_csv():
            res = prediction_data.get()
            if res is None:
                yield ""
                return
            threshold = float(res["threshold"])
            df_out = pd.DataFrame(
                [
                    {
                        "window_index": p["window_index"],
                        "start_sample": p["start_sample"],
                        "end_sample": p["end_sample"],
                        "start_sec": p["start_sec"],
                        "end_sec": p["end_sec"],
                        "probability_open": p["probability_open"],
                        "probability_closed": p["probability_closed"],
                        "threshold": threshold,
                        "predicted_class": p["predicted_class"],
                        "predicted_label": p["predicted_label"],
                    }
                    for p in res["predictions"]
                ]
            )
            buf = io.StringIO()
            df_out.to_csv(buf, index=False)
            yield buf.getvalue()

    return App(app_ui, server)
