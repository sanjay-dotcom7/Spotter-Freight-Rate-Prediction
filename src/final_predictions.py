
import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from pathlib import Path

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

TRAIN_PATH = ROOT / "train-test.csv"
VALIDATION_PATH = ROOT / "data" / "validation.csv"
TEMPLATE_PATH = ROOT / "validation-predictions-template.csv"
DECEMBER_PATH = ROOT / "data" / "december-chart-inputs.csv"

OUTPUT_VALIDATION = ROOT / "validation_predictions.csv"
OUTPUT_DECEMBER = ROOT / "december_predictions.csv"

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("Loading datasets...")

train_df = pd.read_csv(TRAIN_PATH)
validation_df = pd.read_csv(VALIDATION_PATH)
template_df = pd.read_csv(TEMPLATE_PATH)
december_df = pd.read_csv(DECEMBER_PATH)

train_df["date"] = pd.to_datetime(train_df["date"])
validation_df["date"] = pd.to_datetime(validation_df["date"])
december_df["date"] = pd.to_datetime(december_df["date"])

print("Training rows:", len(train_df))
print("Validation rows:", len(validation_df))
print("December rows:", len(december_df))

# --------------------------------------------------
# 3. FEATURE ENGINEERING
# --------------------------------------------------

# --------------------------------------------------
# 3. CITY COORDINATE LOOKUP
# --------------------------------------------------

# Build a coordinate lookup using the training data
pickup_coords = train_df[
    ["pickup", "pickup_lat", "pickup_lon"]
].rename(columns={
    "pickup": "city",
    "pickup_lat": "lat",
    "pickup_lon": "lon"
})

delivery_coords = train_df[
    ["delivery", "delivery_lat", "delivery_lon"]
].rename(columns={
    "delivery": "city",
    "delivery_lat": "lat",
    "delivery_lon": "lon"
})

city_coords = pd.concat(
    [pickup_coords, delivery_coords],
    ignore_index=True
).groupby("city")[["lat", "lon"]].median()

print("Cities with coordinate information:", len(city_coords))


# --------------------------------------------------
# 4. FEATURE ENGINEERING
# --------------------------------------------------

def add_features(data):

    data = data.copy()

    # Recover missing coordinate columns using city names
    if "pickup_lat" not in data.columns:
        data["pickup_lat"] = data["pickup"].map(city_coords["lat"])

    if "pickup_lon" not in data.columns:
        data["pickup_lon"] = data["pickup"].map(city_coords["lon"])

    if "delivery_lat" not in data.columns:
        data["delivery_lat"] = data["delivery"].map(city_coords["lat"])

    if "delivery_lon" not in data.columns:
        data["delivery_lon"] = data["delivery"].map(city_coords["lon"])

    # Fill any missing coordinates
    data["pickup_lat"] = data["pickup_lat"].fillna(
        data["pickup"].map(city_coords["lat"])
    )

    data["pickup_lon"] = data["pickup_lon"].fillna(
        data["pickup"].map(city_coords["lon"])
    )

    data["delivery_lat"] = data["delivery_lat"].fillna(
        data["delivery"].map(city_coords["lat"])
    )

    data["delivery_lon"] = data["delivery_lon"].fillna(
        data["delivery"].map(city_coords["lon"])
    )

    coordinate_columns = [
        "pickup_lat", "pickup_lon",
        "delivery_lat", "delivery_lon"
    ]

    if data[coordinate_columns].isna().any().any():
        raise ValueError("Some cities have no coordinate information!")

    # Date features
    data["month"] = data["date"].dt.month
    data["day"] = data["date"].dt.day
    data["day_of_week"] = data["date"].dt.day_of_week
    data["day_of_year"] = data["date"].dt.day_of_year

    data["is_weekend"] = (
        data["day_of_week"] >= 5
    ).astype(int)

    # Geographic features
    data["lat_diff"] = (
        data["pickup_lat"] - data["delivery_lat"]
    ).abs()

    data["lon_diff"] = (
        data["pickup_lon"] - data["delivery_lon"]
    ).abs()

    lat1 = np.radians(data["pickup_lat"])
    lat2 = np.radians(data["delivery_lat"])
    lon1 = np.radians(data["pickup_lon"])
    lon2 = np.radians(data["delivery_lon"])

    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2)
        * np.sin((lon2 - lon1) / 2) ** 2
    )

    data["geo_distance"] = (
        3958.8 * 2 * np.arcsin(np.sqrt(a))
    )

    return data.drop(
        columns=["load_id", "date"],
        errors="ignore"
    )

# --------------------------------------------------
# 4. PREPARE FEATURES AND TARGET
# --------------------------------------------------

X_train = add_features(train_df)
y_train = train_df["posted_rate"]

X_validation = add_features(validation_df)
X_december = add_features(december_df)

# December inputs do not contain these two features.
# Fill them using the training dataset averages.
X_december["market_index"] = train_df["market_index"].mean()
X_december["quote_signal"] = train_df["quote_signal"].mean()

# Match the exact training feature order.


# Remove target from training features
X_train = X_train.drop(columns=["posted_rate"])

# Ensure identical feature order
X_validation = X_validation[X_train.columns]
X_december = X_december[X_train.columns]

cat_features = [
    "pickup",
    "delivery",
    "equipment"
]

# --------------------------------------------------
# 5. TRAIN FINAL MODEL
# --------------------------------------------------

print("\nTraining final CatBoost model...")

model = CatBoostRegressor(
    iterations=244,
    depth=8,
    learning_rate=0.05,
    loss_function="MAE",
    random_seed=42,
    verbose=100
)

model.fit(
    X_train,
    y_train,
    cat_features=cat_features
)

print("\nModel training completed!")

# --------------------------------------------------
# 6. VALIDATION PREDICTIONS
# --------------------------------------------------

print("\nGenerating validation predictions...")

validation_predictions = model.predict(X_validation)

validation_predictions = np.maximum(
    validation_predictions, 0.01
)

# Preserve template order and IDs
template_df["predicted_rate"] = template_df["load_id"].map(
    dict(zip(validation_df["load_id"], validation_predictions))
)

if template_df["predicted_rate"].isna().any():
    raise ValueError("Some validation IDs were not matched!")

template_df = template_df[
    ["load_id", "predicted_rate"]
]

template_df.to_csv(
    OUTPUT_VALIDATION,
    index=False
)

print("Saved:", OUTPUT_VALIDATION)

# --------------------------------------------------
# 7. DECEMBER PREDICTIONS
# --------------------------------------------------

print("\nGenerating December predictions...")

december_predictions = model.predict(X_december)

december_predictions = np.maximum(
    december_predictions, 0.01
)

december_output = december_df.copy()

december_output["predicted_rate"] = december_predictions

december_output["date"] = (
    december_output["date"].dt.strftime("%Y-%m-%d")
)

december_output = december_output[
    [
        "pickup",
        "delivery",
        "distance",
        "equipment",
        "weight",
        "date",
        "predicted_rate"
    ]
]

december_output.to_csv(
    OUTPUT_DECEMBER,
    index=False
)

print("Saved:", OUTPUT_DECEMBER)

# --------------------------------------------------
# 8. BASIC VALIDATION
# --------------------------------------------------

print("\n========== OUTPUT CHECK ==========")

print("Validation rows:", len(template_df))
print("Validation missing:", template_df["predicted_rate"].isna().sum())
print("Validation minimum:", template_df["predicted_rate"].min())

print("\nDecember rows:", len(december_output))
print("December missing:", december_output["predicted_rate"].isna().sum())
print("December minimum:", december_output["predicted_rate"].min())

print("\nAll predictions generated successfully!")
