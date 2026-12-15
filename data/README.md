
# Dataset Setup

## 1. Download the Porto Taxi Dataset

The project uses the Porto Taxi Service Trajectory Prediction dataset from the ECML/PKDD 2015 challenge.

Official UCI source:

https://archive.ics.uci.edu/dataset/339/taxi+service+trajectory+prediction+challenge+ecml+pkdd+2015

Alternative Kaggle source:

https://www.kaggle.com/c/pkdd-15-predict-taxi-service-trajectory-i/data

Download the dataset and place the CSV file here:

`data/raw/train.csv`

The dataset contains approximately 1.7 million taxi trips and is approximately 2 GB uncompressed.

## 2. Dataset Format

The expected columns include:

- TRIP_ID
- CALL_TYPE
- ORIGIN_CALL
- ORIGIN_STAND
- TAXI_ID
- TIMESTAMP
- DAY_TYPE
- MISSING_DATA
- POLYLINE

The POLYLINE column contains GPS coordinates encoded as a string.

Each coordinate is represented as:

`[longitude, latitude]`

GPS observations are recorded at 15-second intervals.

## 3. Generate Processed Datasets

From the repository root, run:

```bash
python -m src.data.preprocess
```

The preprocessing pipeline generates three datasets:

- `windows_8.npz`: 8 historical steps (2 hours).
- `windows_16.npz`: 16 historical steps (4 hours).
- `windows_24.npz`: 24 historical steps (6 hours).

All three datasets use the same target timestamps, target values, and chronological split assignments.

Each file contains:

- `X`: historical TCI input sequences.
- `y`: future TCI targets.
- `split`: train, validation, or test assignment.

The prediction horizon is 2 time steps (30 minutes).

Generated files are saved under `data/processed/` by default.

## 4. Storage

The raw dataset, processed NPZ files, and model checkpoints are excluded from Git tracking because of their size.

They should be stored separately, for example in Google Drive, and made accessible to team members when reproducing the experiments.
