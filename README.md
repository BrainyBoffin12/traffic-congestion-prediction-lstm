
# Traffic Congestion Prediction Using LSTM and GPS Probe Data

## 1. Project Overview

This project investigates short-term urban traffic congestion prediction using GPS trajectories collected from taxis operating in Porto, Portugal.

Instead of relying on fixed road sensors, the project uses GPS probe data from moving vehicles to estimate traffic conditions across a spatial grid.

The objective is to calculate a continuous Traffic Congestion Index (TCI), ranging from 0 to 1, and forecast its future value using a Long Short-Term Memory (LSTM) neural network.

This is a regression problem, not a classification problem.

## 2. Dataset

We use the Porto Taxi Service Trajectory Prediction dataset from the ECML/PKDD 2015 challenge.

- Location: Porto, Portugal
- Fleet: 442 taxis
- Period: approximately one year (2013–2014)
- Size: approximately 1.7 million trips
- Main information: timestamped GPS trajectories

Dataset source:

https://archive.ics.uci.edu/dataset/339/taxi+service+trajectory+prediction+challenge+ecml+pkdd+2015

Download the dataset and place the CSV file at:

`data/raw/train.csv`

See `data/README.md` for detailed instructions.

The raw dataset and generated datasets are not included in this GitHub repository because of their size. Processed datasets and model checkpoints must be generated or obtained separately.

## 3. Traffic Congestion Index

The city is divided into spatial grid cells of approximately 2 km. GPS observations are aggregated into 15-minute time intervals.

The average speed is calculated from consecutive GPS points using the Haversine distance and the 15-second GPS sampling interval.

The Traffic Congestion Index is defined as:

\[
TCI = \operatorname{clip}\left(1 -
\frac{\text{mean speed}}{\text{free-flow speed}}, 0, 1\right)
\]

The free-flow reference is the 95th-percentile speed for each cell, calculated using training-period observations only.

- TCI close to 0: relatively free-flowing traffic.
- TCI close to 1: severe congestion.

## 4. Preprocessing and Leakage Prevention

An important part of our work was improving the original preprocessing pipeline to avoid information leakage between training, validation, and test periods.

The corrected pipeline includes:

- Chronological separation of training, validation, and test periods.
- Selection of active grid cells using training-period observations only.
- Calculation of free-flow speed using training data only.
- Missing-value imputation using training-period medians.
- No backward filling from future observations.
- Preservation of an observation mask so imputed values are not treated as genuine evaluation targets.
- Consistent target timestamps across all experimental window sizes.

These measures help ensure that future information is not used to construct historical training features or evaluation targets.

## 5. LSTM Model

We use an LSTM network to forecast the TCI value 30 minutes ahead.

The model architecture is:

- 2 LSTM layers
- 64 hidden units
- Dropout: 0.2
- Fully connected regression head
- Sigmoid output to constrain predictions to [0, 1]

Training configuration:

- Optimizer: Adam
- Learning rate: 0.001
- Loss function: Mean Absolute Error (MAE)
- Random seed: 42
- Early stopping based on validation MAE

## 6. Our Experimental Contribution

Our main contribution investigates whether increasing the historical input window improves short-term congestion forecasting.

We compare three configurations while keeping the model architecture and other training parameters unchanged.

| Model | Historical input | Forecast horizon |
|---|---:|---:|
| LSTM 8-step | 2 hours | 30 minutes |
| LSTM 16-step | 4 hours | 30 minutes |
| LSTM 24-step | 6 hours | 30 minutes |

All experiments use the same target timestamps and data splits, allowing a fair comparison of the input-window lengths.

## 7. Experimental Results

The following results were obtained on the held-out test set.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| LSTM 8-step | 0.16307 | 0.21173 | 0.19337 |
| LSTM 16-step | 0.16259 | 0.21129 | 0.19665 |
| LSTM 24-step | **0.16229** | **0.21109** | **0.19817** |
| Persistence baseline | 0.18648 | 0.24750 | -0.10224 |

The 24-step model achieved the best results across all three reported test metrics.

However, the improvement over the 8-step model was modest. This suggests that longer historical context can help, but the benefit is limited in the current experimental setting.

The results also show that all three LSTM configurations outperform the persistence baseline.

## 8. Repository Structure

```text
traffic-congestion-prediction-lstm/
├── data/
│   ├── raw/
│   ├── processed/
│   └── README.md
├── results/
│   ├── window_comparison.csv
│   └── window_comparison.png
├── src/
│   ├── baseline/
│   ├── data/
│   │   ├── dataset.py
│   │   └── preprocess.py
│   ├── models/
│   │   └── lstm.py
│   ├── config.py
│   ├── train.py
│   └── evaluate.py
├── tests/
├── checkpoints/
├── .gitignore
├── requirements.txt
├── LICENSE
└── README.md
```

## 9. Installation and Execution

Install the dependencies:

```bash
pip install -r requirements.txt
```

Download the Porto dataset and place it at `data/raw/train.csv`.

Generate the processed datasets:

```bash
python -m src.data.preprocess
```

Train the three configurations using their respective generated datasets:

```bash
python -m src.train --data data/processed/windows_8.npz --ckpt checkpoints/lstm_8step.pt --epochs 20 --train-stride 8 --batch-size 512

python -m src.train --data data/processed/windows_16.npz --ckpt checkpoints/lstm_16step.pt --epochs 20 --train-stride 8 --batch-size 512

python -m src.train --data data/processed/windows_24.npz --ckpt checkpoints/lstm_24step.pt --epochs 20 --train-stride 8 --batch-size 512
```

Evaluate a trained model:

```bash
python -m src.evaluate --data data/processed/windows_24.npz --ckpt checkpoints/lstm_24step.pt
```

Run the tests:

```bash
python -m pytest tests/ -v
```

Training and preprocessing can require substantial memory and computation. Google Colab with GPU acceleration is a suitable environment for reproducing the experiments.

## 10. Limitations and Future Work

The project uses grid-based aggregation instead of road-segment map matching. Consequently, different roads within the same grid cell may share similar congestion estimates.

Other limitations include:

- Dependence on the spatial and temporal resolution selected.
- Limited improvement from increasing the historical input window.
- Evaluation based on one experimental random seed.
- The current approach does not explicitly model spatial relationships between neighboring grid cells.

Future work could investigate spatial-temporal architectures, additional traffic information, and more extensive experiments across different forecasting horizons.

## 11. Original Project and Attribution

This project is based on and extends the original MIT-licensed repository by Edmund Mawutor Fianko:

https://github.com/fianko-edmund/Traffic-Congestion-Prediction-Using-LSTM-and-Probe-Data

The original MIT license and copyright notice are retained in this repository.

Our team modified and extended the preprocessing pipeline, addressed data leakage, conducted historical-window experiments, and evaluated the resulting models.

## License

MIT License. See `LICENSE` for details.
