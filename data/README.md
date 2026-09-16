# Data setup

This is the one project in this set with no download script — the file
needs to come from you, since neither of its real hosts is reachable from
an automated fetch.

## Option 1: UCI Machine Learning Repository (no account needed)

https://archive.ics.uci.edu/dataset/339/taxi+service+trajectory+prediction+challenge+ecml+pkdd+2015

Click through to the data download link on that page. Save the result as
`data/raw/train.csv`.

## Option 2: Kaggle (needs a free account)

https://www.kaggle.com/c/pkdd-15-predict-taxi-service-trajectory-i/data

This is the original competition the dataset was built for. Same data,
just a different host.

Either way, you're looking for a single CSV file named `train.csv`
(roughly 1.7 million rows, ~2GB uncompressed).

## Format

```
TRIP_ID, CALL_TYPE, ORIGIN_CALL, ORIGIN_STAND, TAXI_ID, TIMESTAMP,
DAY_TYPE, MISSING_DATA, POLYLINE
```

`POLYLINE` is the important column: a JSON-style string containing every
GPS ping for that trip, one pair per 15 seconds:

```
"[[-8.618643,41.141412],[-8.618499,41.141376],...]"
```

Note the order — it's `[longitude, latitude]`, not `[latitude, longitude]`.

`TIMESTAMP` is a Unix epoch second marking when the trip started; each
subsequent point in POLYLINE is 15 seconds after the last.

## Running preprocessing

```
python -m src.data.preprocess
```

This is the slow step — it processes the raw CSV in chunks (never loading
the whole 1.7M-row file into one DataFrame at once) and walks every
consecutive pair of GPS points in every trip to compute a speed
observation. On the full dataset, expect this to take a while; there's no
shortcut around reading every row once.

Output is `data/processed/windows.npz` — sliding-window TCI sequences,
split chronologically into train/val/test.
