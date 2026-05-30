from pathlib import Path
import sys
import pickle

import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from preprocessing import add_time_features, add_distance_features


categorical_cols = ["gender", "merch", "cat_id", "one_city", "us_state", "jobs"]
continuous_cols = ["amount", "population_city", "distance"]
target_col = "target"
n_cats = 50

artifacts_dir = PROJECT_ROOT / "artifacts"
artifacts_dir.mkdir(exist_ok=True)


def prepare_train_data():
    train = pd.read_csv(PROJECT_ROOT / "train_data" / "train.csv").drop(
        columns=["name_1", "name_2", "street", "post_code"],
        errors="ignore"
    )

    train = add_time_features(train)

    for col in categorical_cols:
        new_col = col + "_cat"

        temp_df = (
            train
            .groupby(col, dropna=False)[[target_col]]
            .count()
            .sort_values(target_col, ascending=False)
            .reset_index()
            .set_axis([col, "count"], axis=1)
            .reset_index()
        )

        temp_df["index"] = temp_df.apply(
            lambda x: np.nan if pd.isna(x[col]) else x["index"],
            axis=1
        )

        temp_df[new_col] = [
            "cat_NAN" if pd.isna(x)
            else "cat_" + str(x) if x < n_cats
            else f"cat_{n_cats}+"
            for x in temp_df["index"]
        ]

        train = train.merge(temp_df[[col, new_col]], how="left", on=col)

    train = add_distance_features(train)

    return train


print("Loading and processing train data...")
train = prepare_train_data()

category_mappings = {}

for col in categorical_cols:
    new_col = col + "_cat"
    category_mappings[col] = train[[col, new_col]].drop_duplicates()

mean_encodings = {}

encoded_cat_cols = [x + "_cat" for x in categorical_cols]
encoded_cat_cols.extend(["hour", "year", "month", "day_of_month", "day_of_week"])

for col in encoded_cat_cols:
    means_tb = (
        train.groupby(col)[[target_col]]
        .mean()
        .reset_index()
        .rename(columns={target_col: f"{col}_mean_enc"})
    )

    mean_encodings[col] = means_tb

continuous_means = train[continuous_cols].mean().to_dict()

artifacts = {
    "category_mappings": category_mappings,
    "mean_encodings": mean_encodings,
    "continuous_means": continuous_means,
    "categorical_cols": categorical_cols,
    "continuous_cols": ["amount", "population_city"],
}

output_path = artifacts_dir / "preprocessor.pkl"

with open(output_path, "wb") as f:
    pickle.dump(artifacts, f)

print(f"Saved preprocessor artifacts to {output_path}")