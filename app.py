
import streamlit as st
import numpy as np
import pandas as pd
import torch
import altair as alt

from pathlib import Path
from src.models.lstm import LSTMCongestionForecaster


# --------------------------------------------------
# Project configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"
DATA_DIR = PROJECT_DIR / "data" / "processed"

DEVICE = torch.device("cpu")

WINDOWS = {
    "2 hours": 8,
    "4 hours": 16,
    "6 hours": 24,
}


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="SmartTraffic - Congestion Prediction",
    page_icon="🚦",
    layout="wide",
)

st.title("🚦 SmartTraffic: Traffic Congestion Prediction")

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
# Load dataset
# --------------------------------------------------

@st.cache_data
def load_dataset(window_steps):

    dataset_path = DATA_DIR / f"windows_{window_steps}.npz"

    data = np.load(dataset_path)

    X = data["X"]
    y = data["y"]
    split = data["split"]

    test_mask = split == "test"

    return X[test_mask], y[test_mask]


# --------------------------------------------------
# Load model
# --------------------------------------------------

@st.cache_resource
def load_model(window_steps):

    model_path = CHECKPOINT_DIR / f"lstm_{window_steps}step.pt"

    model = LSTMCongestionForecaster(
        input_size=1,
        hidden_size=64,
        num_layers=2,
        dropout=0.2,
    )

    state_dict = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    return model


# --------------------------------------------------
# Make prediction
# --------------------------------------------------

def predict(model, sequence):

    x = torch.tensor(
        sequence,
        dtype=torch.float32,
    ).reshape(1, -1, 1)

    with torch.no_grad():

        prediction = model(x.to(DEVICE))

    return float(prediction.item())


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


# --------------------------------------------------
# Forecast data
# --------------------------------------------------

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

        "Label": [
            f"Actual: {actual_value:.4f}",
            f"LSTM: {selected_prediction:.4f}",
            f"Persistence: {persistence_prediction:.4f}",
        ],

        # Label positions are separate from actual marker positions.
        "LabelTCI": [
            actual_value,
            min(selected_prediction + 0.04, 0.95),
            max(persistence_prediction - 0.04, 0.05),
        ],
    }
)


# --------------------------------------------------
# Historical line
# --------------------------------------------------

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
                    100,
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


# --------------------------------------------------
# Forecast markers
# --------------------------------------------------

forecast_chart = (
    alt.Chart(forecast_data)
    .mark_point(
        filled=True,
        size=220,
        stroke="white",
        strokeWidth=1.5,
    )
    .encode(
        x=alt.X("Minutes:Q"),

        y=alt.Y(
            "TCI:Q",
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


# --------------------------------------------------
# Forecast labels
# --------------------------------------------------

forecast_labels = (
    alt.Chart(forecast_data)
    .mark_text(
        align="left",
        dx=10,
        fontSize=11,
        fontWeight="bold",
    )
    .encode(
        x=alt.X("Minutes:Q"),

        y=alt.Y(
            "LabelTCI:Q",
            scale=alt.Scale(domain=[0, 1]),
        ),

        text="Label:N",

        color=alt.Color(
            "Forecast:N",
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
            legend=None,
        ),
    )
)


# --------------------------------------------------
# Forecast reference line
# --------------------------------------------------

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


# --------------------------------------------------
# Combine chart layers
# --------------------------------------------------

final_chart = (
    history_chart
    + forecast_reference
    + forecast_chart
    + forecast_labels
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

        sequence = model_X[sample_index]

        prediction = predict(
            comparison_model,
            sequence,
        )

        actual = float(model_y[sample_index])

        persistence = float(sequence[-1])

        comparison.append(
            {
                "Input window": label,
                "Actual TCI": actual,
                "LSTM prediction": prediction,
                "Persistence prediction": persistence,
                "LSTM absolute error": abs(prediction - actual),
                "Persistence absolute error": abs(persistence - actual),
            }
        )

    comparison_df = pd.DataFrame(comparison)

    st.dataframe(
        comparison_df.round(4),
        use_container_width=True,
        hide_index=True,
    )


# --------------------------------------------------
# Methodology
# --------------------------------------------------

with st.expander("About the methodology"):

    st.markdown(
        """
        **Dataset:** Porto taxi GPS trajectories (ECML/PKDD 2015).

        **Temporal aggregation:** 15-minute intervals.

        **Congestion indicator:** Traffic Congestion Index (TCI),
        calculated from average speed relative to estimated
        free-flow speed.

        **Prediction model:** Long Short-Term Memory (LSTM).

        **Input windows:**
        - 2 hours (8 observations)
        - 4 hours (16 observations)
        - 6 hours (24 observations)

        **Forecast horizon:** 30 minutes.

        **Evaluation:** Mean Absolute Error (MAE),
        Root Mean Squared Error (RMSE), and R².

        **Baseline:** Persistence prediction, using the
        last observed TCI as the future prediction.

        The models are evaluated using chronological test data.
        """
    )
