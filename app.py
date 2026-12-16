
import streamlit as st
import numpy as np
import pandas as pd
import torch
import altair as alt

from pathlib import Path

from src.models.lstm import LSTMCongestionForecaster


# --------------------------------------------------
# Application configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Traffic Congestion Predictor",
    page_icon="🚦",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent

CHECKPOINT_DIR = ROOT / "checkpoints"
DATA_DIR = ROOT / "data" / "processed"

WINDOWS = {
    "2 hours": 8,
    "4 hours": 16,
    "6 hours": 24,
}

DEVICE = torch.device("cpu")


# --------------------------------------------------
# Dataset loading
# --------------------------------------------------

@st.cache_data
def load_dataset(window_steps):

    data_path = DATA_DIR / f"windows_{window_steps}.npz"

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}"
        )

    data = np.load(data_path)

    X = data["X"]
    y = data["y"]
    split = data["split"]

    test_mask = split == "test"

    X_test = X[test_mask].astype(np.float32)
    y_test = y[test_mask].astype(np.float32)

    return X_test, y_test


# --------------------------------------------------
# Model loading
# --------------------------------------------------

@st.cache_resource
def load_model(window_steps):

    checkpoint_path = (
        CHECKPOINT_DIR /
        f"lstm_{window_steps}step.pt"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    model = LSTMCongestionForecaster(
        input_size=1,
        hidden_size=64,
        num_layers=2,
        dropout=0.2,
    )

    state_dict = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    return model


# --------------------------------------------------
# Prediction
# --------------------------------------------------

def predict(model, sequence):

    input_tensor = torch.from_numpy(
        np.asarray(sequence, dtype=np.float32)
    ).unsqueeze(0).unsqueeze(-1)

    input_tensor = input_tensor.to(DEVICE)

    with torch.no_grad():

        prediction = model(input_tensor)

    return float(prediction.cpu().item())


# --------------------------------------------------
# Main application
# --------------------------------------------------

st.title("🚦 Traffic Congestion Predictor")

st.markdown(
    """
    This application demonstrates short-term traffic
    congestion forecasting using LSTM neural networks.

    Select a historical observation window and explore
    the model's prediction for the next 30 minutes.
    """
)

st.info(
    "This demonstration uses historical test observations "
    "from Porto taxi GPS data. It does not provide live traffic predictions."
)


# --------------------------------------------------
# Sidebar controls
# --------------------------------------------------

st.sidebar.header("Prediction settings")

selected_window = st.sidebar.selectbox(
    "Historical input window",
    list(WINDOWS.keys()),
    index=2,
)

steps = WINDOWS[selected_window]

compare_models = st.sidebar.checkbox(
    "Compare all three models",
    value=False,
)


# --------------------------------------------------
# Load selected model and dataset
# --------------------------------------------------

try:

    X_test, y_test = load_dataset(steps)

    model = load_model(steps)

except Exception as error:

    st.error(f"Unable to load model or dataset: {error}")
    st.stop()


# --------------------------------------------------
# Sample selection
# --------------------------------------------------

sample_index = st.sidebar.slider(
    "Test sample index",
    min_value=0,
    max_value=len(X_test) - 1,
    value=0,
    step=1,
)

selected_sequence = X_test[sample_index]

actual_value = float(y_test[sample_index])

selected_prediction = predict(
    model,
    selected_sequence,
)

persistence_prediction = float(
    selected_sequence[-1]
)


# --------------------------------------------------
# Prediction results
# --------------------------------------------------

st.subheader("Prediction results")

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Actual future TCI",
        f"{actual_value:.4f}",
    )

with col2:

    st.metric(
        "LSTM prediction",
        f"{selected_prediction:.4f}",
        delta=f"{selected_prediction - actual_value:+.4f}",
    )

with col3:

    st.metric(
        "Persistence prediction",
        f"{persistence_prediction:.4f}",
    )


# --------------------------------------------------
# Historical traffic congestion graph
# --------------------------------------------------

st.subheader("Historical traffic congestion and forecast")

# Historical observations:
# Each observation represents 15 minutes.
# The final input observation is time 0.

history_minutes = [
    -15 * (steps - 1 - i)
    for i in range(steps)
]

history_data = pd.DataFrame(
    {
        "Minutes": history_minutes,
        "TCI": selected_sequence,
    }
)

# Three forecast values at the same future time.

forecast_data = pd.DataFrame(
    {
        "Minutes": [30, 30, 30],

        "TCI": [
            actual_value,
            selected_prediction,
            persistence_prediction,
        ],

        "Forecast": [
            "Actual future TCI",
            "LSTM prediction",
            "Persistence prediction",
        ],
    }
)

# Historical line.

history_chart = (
    alt.Chart(history_data)
    .mark_line(
        color="#2878B5",
        strokeWidth=3,
        point=alt.OverlayMarkDef(
            filled=True,
            size=55,
        ),
    )
    .encode(
        x=alt.X(
            "Minutes:Q",
            title="Minutes relative to final input observation",
            scale=alt.Scale(
                domain=[
                    -15 * (steps - 1),
                    40,
                ]
            ),
        ),

        y=alt.Y(
            "TCI:Q",
            title="Traffic Congestion Index",
            scale=alt.Scale(domain=[0, 1]),
        ),

        tooltip=[
            alt.Tooltip("Minutes:Q", title="Minutes"),
            alt.Tooltip("TCI:Q", title="Historical TCI", format=".4f"),
        ],
    )
)

# Forecast markers.

forecast_chart = (
    alt.Chart(forecast_data)
    .mark_point(
        filled=True,
        size=220,
        stroke="white",
        strokeWidth=1.5,
    )
    .encode(
        x=alt.X(
            "Minutes:Q",
            title="Minutes relative to final input observation",
        ),

        y=alt.Y(
            "TCI:Q",
            title="Traffic Congestion Index",
            scale=alt.Scale(domain=[0, 1]),
        ),

        color=alt.Color(
            "Forecast:N",
            title="Forecast values",
            scale=alt.Scale(
                domain=[
                    "Actual future TCI",
                    "LSTM prediction",
                    "Persistence prediction",
                ],
                range=[
                    "#2CA02C",
                    "#E45756",
                    "#F2A541",
                ],
            ),
        ),

        shape=alt.Shape(
            "Forecast:N",
            title="Forecast values",
            scale=alt.Scale(
                domain=[
                    "Actual future TCI",
                    "LSTM prediction",
                    "Persistence prediction",
                ],
                range=[
                    "circle",
                    "diamond",
                    "square",
                ],
            ),
        ),

        tooltip=[
            alt.Tooltip("Forecast:N", title="Forecast"),
            alt.Tooltip("TCI:Q", title="TCI", format=".4f"),
            alt.Tooltip("Minutes:Q", title="Forecast time"),
        ],
    )
)

# Forecast time reference line.

forecast_reference = (
    alt.Chart(
        pd.DataFrame({"Minutes": [30]})
    )
    .mark_rule(
        color="gray",
        strokeDash=[5, 5],
        opacity=0.7,
    )
    .encode(
        x="Minutes:Q",
    )
)

# Combine all chart layers.

final_chart = (
    history_chart +
    forecast_reference +
    forecast_chart
).properties(
    height=400,
).interactive()

st.altair_chart(
    final_chart,
    use_container_width=True,
)

st.caption(
    "Historical observations are recorded every 15 minutes. "
    "The forecast target is 30 minutes after the final input observation. "
    "Hover over the forecast markers to inspect their exact values."
)


# --------------------------------------------------
# Compare all three models
# --------------------------------------------------

if compare_models:

    st.subheader("Comparison of historical input windows")

    comparison = []

    for label, window_steps in WINDOWS.items():

        model_X, model_y = load_dataset(window_steps)

        comparison_model = load_model(window_steps)

        prediction = predict(
            comparison_model,
            model_X[sample_index],
        )

        actual = float(model_y[sample_index])

        persistence = float(
            model_X[sample_index][-1]
        )

        comparison.append(
            {
                "Input window": label,
                "Predicted TCI": round(prediction, 5),
                "Actual TCI": round(actual, 5),
                "Persistence": round(persistence, 5),
                "Absolute error": round(
                    abs(prediction - actual),
                    5,
                ),
            }
        )

    comparison_df = pd.DataFrame(comparison)

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True,
    )


# --------------------------------------------------
# Methodology
# --------------------------------------------------

with st.expander("About the model and methodology"):

    st.markdown(
        """
        **Model architecture**

        - Two-layer LSTM
        - Hidden size: 64
        - Dropout: 0.2
        - Sigmoid output layer
        - Continuous TCI regression

        **Dataset**

        - Porto taxi GPS trajectories
        - 15-minute temporal aggregation
        - Historical input windows: 2, 4 and 6 hours
        - Forecast horizon: 30 minutes

        **Evaluation**

        - Held-out chronological test observations
        - Mean Absolute Error and RMSE used for evaluation
        - Persistence baseline uses the last historical TCI value

        The Traffic Congestion Index (TCI) is a continuous
        value between 0 and 1.
        """
    )
