from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings("ignore")

RANDOM_STATE = 42

TRAIN_URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt"
TEST_URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt"

COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "class", "level"
]

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]
LABELS = ["Normal", "DoS", "Probe", "R2L", "U2R"]

CATEGORY_MAP = {
    "normal": "Normal",
    # DoS
    "neptune": "DoS", "back": "DoS", "land": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "mailbomb": "DoS", "apache2": "DoS",
    "processtable": "DoS", "udpstorm": "DoS", "worm": "DoS",
    # Probe
    "satan": "Probe", "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # R2L
    "warezclient": "R2L", "guess_passwd": "R2L", "ftp_write": "R2L",
    "imap": "R2L", "phf": "R2L", "multihop": "R2L", "warezmaster": "R2L",
    "spy": "R2L", "xlock": "R2L", "xsnoop": "R2L", "snmpguess": "R2L",
    "snmpgetattack": "R2L", "httptunnel": "R2L", "sendmail": "R2L", "named": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "rootkit": "U2R",
    "perl": "U2R", "sqlattack": "U2R", "xterm": "U2R", "ps": "U2R",
}


def load_dataset(source: str) -> pd.DataFrame:
    df = pd.read_csv(source, names=COLUMNS)
    return df.drop(columns=["level"]).copy()


def map_categories(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["category"] = df["class"].map(CATEGORY_MAP)
    if df["category"].isna().any():
        unknown = sorted(df.loc[df["category"].isna(), "class"].unique())
        raise ValueError(f"Unmapped attack types found: {unknown}")
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["bytes_total"] = df["src_bytes"] + df["dst_bytes"]
    df["bytes_ratio"] = (df["src_bytes"] + 1) / (df["dst_bytes"] + 1)
    df["count_srv_ratio"] = (df["count"] + 1) / (df["srv_count"] + 1)
    df["same_srv_interaction"] = df["same_srv_rate"] * df["dst_host_same_srv_rate"]
    df["error_rate_sum"] = (
        df["serror_rate"] + df["srv_serror_rate"] + df["rerror_rate"] + df["srv_rerror_rate"]
    )
    df["host_error_rate_sum"] = (
        df["dst_host_serror_rate"] + df["dst_host_srv_serror_rate"] +
        df["dst_host_rerror_rate"] + df["dst_host_srv_rerror_rate"]
    )
    return df


def prepare_data():
    train_df = add_features(map_categories(load_dataset(TRAIN_URL)))
    test_df = add_features(map_categories(load_dataset(TEST_URL)))

    train_df = train_df.drop(columns=["num_outbound_cmds", "class"])
    test_df = test_df.drop(columns=["num_outbound_cmds", "class"])

    X_train = train_df.drop(columns=["category"]).copy()
    y_train = train_df["category"].copy()

    X_test = test_df.drop(columns=["category"]).copy()
    y_test = test_df["category"].copy()

    return X_train, y_train, X_test, y_test


def make_sample_weights(y: pd.Series) -> np.ndarray:
    classes = np.array(sorted(y.unique()))
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    weight_map = dict(zip(classes, weights))
    return y.map(weight_map).to_numpy(dtype=float)


def build_pipeline(feature_columns: list[str]) -> Pipeline:
    cat_cols = [c for c in CATEGORICAL_COLS if c in feature_columns]
    num_cols = [c for c in feature_columns if c not in cat_cols]

    preprocess = ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                cat_cols,
            ),
            ("num", "passthrough", num_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    model = RandomForestClassifier(
        n_estimators=600,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    return Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("model", model),
        ]
    )


def cross_validate_model(X: pd.DataFrame, y: pd.Series) -> tuple[float, float]:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        pipeline = build_pipeline(list(X.columns))
        sample_weights = make_sample_weights(y_tr)

        pipeline.fit(X_tr, y_tr, model__sample_weight=sample_weights)
        preds = pipeline.predict(X_val)
        score = f1_score(y_val, preds, average="macro")
        scores.append(score)
        print(f"Fold {fold}: macro F1 = {score:.4f}")

    scores = np.array(scores)
    return float(scores.mean()), float(scores.std())


def save_confusion_matrix(
    y_true: pd.Series,
    y_pred: np.ndarray,
    out_path: str = "confusion_matrix.png",
    labels: list[str] | None = None,
) -> None:
    if labels is None:
        labels = LABELS

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.show()


def main() -> None:
    X_train, y_train, X_test, y_test = prepare_data()

    print(f"Training set: {X_train.shape[0]} rows, {X_train.shape[1]} features")
    print(f"Test set:     {X_test.shape[0]} rows, {X_test.shape[1]} features")

    print("\nTraining class distribution:")
    print(y_train.value_counts())

    print("\nTest class distribution:")
    print(y_test.value_counts())

    print("\nRunning 5-fold cross-validation...")
    cv_mean, cv_std = cross_validate_model(X_train, y_train)
    print(f"\nCV macro F1: {cv_mean:.4f} ± {cv_std:.4f}")

    final_model = build_pipeline(list(X_train.columns))
    full_sample_weights = make_sample_weights(y_train)
    final_model.fit(X_train, y_train, model__sample_weight=full_sample_weights)

    y_pred = final_model.predict(X_test)
    test_macro_f1 = f1_score(y_test, y_pred, average="macro")

    print(f"\nTest macro F1: {test_macro_f1:.4f}\n")
    print("Classification report:\n")
    print(classification_report(y_test, y_pred, labels=LABELS, target_names=LABELS, zero_division=0))

    save_confusion_matrix(y_test, y_pred, out_path="confusion_matrix.png", labels=LABELS)
    print("\nSaved confusion matrix to: confusion_matrix.png")


if __name__ == "__main__":
    main()