import pickle
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import resample


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "mental_health_social_media_dataset.csv"
MODEL_PATH = BASE_DIR / "predictor_model.pkl"

FEATURES = [
    "age",
    "daily_screen_time_min",
    "social_media_time_min",
    "negative_interactions_count",
    "positive_interactions_count",
    "sleep_hours",
    "physical_activity_min",
]
TARGET = "mental_state"


def clean_column_names(dataframe: pd.DataFrame) -> pd.DataFrame:
    dataframe = dataframe.copy()
    dataframe.columns = (
        dataframe.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )
    return dataframe


def load_dataset() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATASET_PATH}. Place mental_health_social_media_dataset.csv in this folder."
        )

    dataframe = pd.read_csv(DATASET_PATH)
    dataframe = clean_column_names(dataframe)

    required_columns = FEATURES + [TARGET]
    missing_columns = [column for column in required_columns if column not in dataframe.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns in dataset: {', '.join(missing_columns)}")

    dataframe = dataframe.dropna(subset=[TARGET])
    for feature in FEATURES:
        dataframe[feature] = pd.to_numeric(dataframe[feature], errors="coerce")

    return dataframe


def balance_training_data(x_train: pd.DataFrame, y_train: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    training_data = x_train.copy()
    training_data[TARGET] = y_train.values

    largest_class_size = training_data[TARGET].value_counts().max()
    balanced_parts = []

    for class_value, class_rows in training_data.groupby(TARGET):
        balanced_class_rows = resample(
            class_rows,
            replace=True,
            n_samples=largest_class_size,
            random_state=42,
        )
        balanced_parts.append(balanced_class_rows)

    balanced_data = pd.concat(balanced_parts).sample(frac=1, random_state=42).reset_index(drop=True)
    balanced_x = balanced_data[FEATURES]
    balanced_y = balanced_data[TARGET]

    return balanced_x, balanced_y


def train_model() -> None:
    dataframe = load_dataset()

    x = dataframe[FEATURES]
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(dataframe[TARGET].astype(str))

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=250,
                    random_state=42,
                    class_weight="balanced",
                    n_jobs=1,
                ),
            ),
        ]
    )

    stratify = y if len(set(y)) > 1 else None
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify,
    )

    y_train_series = pd.Series(y_train, name=TARGET)
    balanced_x_train, balanced_y_train = balance_training_data(x_train, y_train_series)

    model.fit(balanced_x_train, balanced_y_train)
    predictions = model.predict(x_test)

    print(f"Dataset rows used: {len(dataframe)}")
    print("Original class distribution:")
    print(dataframe[TARGET].value_counts())
    print("\nBalanced training class distribution:")
    print(pd.Series(balanced_y_train).map(dict(enumerate(label_encoder.classes_))).value_counts())
    print()
    print(f"Model accuracy: {accuracy_score(y_test, predictions):.2%}")
    print("Classification report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=label_encoder.classes_,
            zero_division=0,
        )
    )

    artifact = {
        "model": model,
        "features": FEATURES,
        "label_encoder": label_encoder,
        "target": TARGET,
        "dataset_rows": len(dataframe),
        "class_distribution": dataframe[TARGET].value_counts().to_dict(),
        "feature_ranges": dataframe[FEATURES].agg(["min", "max"]).to_dict(),
    }

    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(artifact, model_file)

    print(f"Saved trained model to {MODEL_PATH}")


if __name__ == "__main__":
    train_model()
