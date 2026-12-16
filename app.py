
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

from src.models.lstm import LSTMCongestionForecaster


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent
CHECKPOINT_DIR = ROOT / "checkpoints"
DATA_DIR = ROOT / "data" / "processed"

WINDOWS = {
    "2 hours": 8,
    "4 hours": 16,
    "6 hours": 24,
}

st.set_page_config(
    page_title="Traffic Congestion Predictor",
    page_icon="🚦",
    layout="wide",
)


# --------------------------------------------------
# Load datasets and models
# --------------------------------------------------

@st.cache_data
def load_dataset(steps):
    path = DATA_DIR / f"windows_{steps}.npz"

    with np.load(path, allow_pickle=False) as data:
        mask = data["split"] == "test"

        X = data["X"][mask].copy()
        y = data["y"][mask].copy()

    return X, y


@st.cache_resource
def load_model(steps):
    model = LSTMCongestionForecaster(
        input_size=1,
        hidden_size=64,
        num_layers=2,
        dropout=0.2,
    )

    checkpoint_path = CHECKPOINT_DIR / f"lstm_{steps}step.pt"

    state_dict = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model


def predict(model, sequence):
    tensor = torch.from_numpy(
        sequence.astype(np.float32)
    ).unsqueeze(0).unsqueeze(-1)

    with torch.no_grad():
        prediction = model(tensor).item()

    return float(prediction)


def tci_description(value):
    return f"{value:.4f} (TCI scale: 0–1)"


# --------------------------------------------------
# Application interface
# --------------------------------------------------

st.title("🚦 Traffic Congestion Predictor")

st.markdown(
    """
    **Short-term traffic congestion forecasting using LSTM**

    This demonstration uses historical test observations from
    the Porto taxi trajectory dataset to predict the Traffic
    Congestion Index (TCI) 30 minutes ahead.
    """
)

st.info(
    "This is an offline demonstration using historical test data. "
    "It does not provide live traffic information."
)

st.sidebar.header("Prediction settings")

selected_window = st.sidebar.selectbox(
    "Historical input window",
    list(WINDOWS.keys()),
    index=2,
)

steps = WINDOWS[selected_window]

st.sidebar.caption(
    f"{steps} observations × 15 minutes = {steps * 15 // 60} hours"
)

compare_models = st.sidebar.checkbox(
    "Compare all three models",
    value=True,
)

# --------------------------------------------------
# Load selected test sample
# --------------------------------------------------

X, y = load_dataset(steps)

sample_index = st.sidebar.slider(
    "Test sample index",
    min_value=0,
    max_value=len(X) - 1,
    value=0,
)

selected_sequence = X[sample_index]
actual_value = float(y[sample_index])

selected_model = load_model(steps)
selected_prediction = predict(selected_model, selected_sequence)

persistence_prediction = float(selected_sequence[-1])

# --------------------------------------------------
# Main prediction metrics
# --------------------------------------------------

st.subheader("Prediction results")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Predicted TCI",
        f"{selected_prediction:.4f}",
    )

with col2:
    st.metric(
        "Actual TCI",
        f"{actual_value:.4f}",
    )

with col3:
    st.metric(
        "Persistence baseline",
        f"{persistence_prediction:.4f}",
    )

st.caption(
    "The actual TCI is displayed for evaluation because "
    "the selected observation belongs to the held-out test set."
)

# --------------------------------------------------
# Historical sequence and forecast chart
# --------------------------------------------------

st.subheader("Historical traffic congestion")

history_labels = [
    f"-{15 * (steps - 1 - i)} min"
    for i in range(steps)
]

chart_data = pd.DataFrame(
    {
        "Historical TCI": list(selected_sequence) + [np.nan],
        "Actual future TCI": [np.nan] * steps + [actual_value],
        "LSTM prediction": [np.nan] * steps + [selected_prediction],
        "Persistence prediction": [np.nan] * steps
        + [persistence_prediction],
    },
    index=history_labels + ["+30 min"],
)

st.line_chart(chart_data, height=350)

st.caption(
    "Each historical observation represents a 15-minute interval. "
    "The forecast target is 30 minutes after the final input observation."
)

# --------------------------------------------------
# Compare all three models
# --------------------------------------------------

if compare_models:

    st.subheader("Comparison of historical input windows")

    comparison = []

    for label, window_steps in WINDOWS.items():

        model_X, model_y = load_dataset(window_steps)

        model = load_model(window_steps)

        prediction = predict(
            model,
            model_X[sample_index],
        )

        comparison.append(
            {
                "Input window": label,
                "Predicted TCI": round(prediction, 5),
                "Actual TCI": round(float(model_y[sample_index]), 5),
                "Persistence": round(
                    float(model_X[sample_index][-1]), 5
                ),
                "Absolute error": round(
                    abs(prediction - float(model_y[sample_index])), 5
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
        - Mean Absolute Error can be inspected per sample
        - Persistence baseline uses the last historical TCI value

        The TCI is a continuous value between 0 and 1.
        """
    )

st.divider()

st.caption(
    "Academic project – Traffic Congestion Prediction Using LSTM and Probe Data"
)
