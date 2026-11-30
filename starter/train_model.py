"""Train the census salary model, save it, and write slice metrics.

Run from the project root:
    python -m starter.train_model
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from starter.config import (
    CAT_FEATURES,
    DATA_PATH,
    LABEL,
    MODEL_DIR,
    SLICE_OUTPUT,
)
from starter.ml.data import process_data
from starter.ml.model import (
    compute_model_metrics,
    inference,
    performance_on_slices,
    save_artifacts,
    train_model,
)


def main():
    # The cleaned CSV has no spaces after commas.
    data = pd.read_csv(DATA_PATH)

    train, test = train_test_split(
        data, test_size=0.20, random_state=42, stratify=data[LABEL]
    )

    X_train, y_train, encoder, lb = process_data(
        train, categorical_features=CAT_FEATURES, label=LABEL, training=True
    )
    X_test, y_test, _, _ = process_data(
        test,
        categorical_features=CAT_FEATURES,
        label=LABEL,
        training=False,
        encoder=encoder,
        lb=lb,
    )

    model = train_model(X_train, y_train)
    save_artifacts(model, encoder, lb, MODEL_DIR)

    preds = inference(model, X_test)
    precision, recall, fbeta = compute_model_metrics(y_test, preds)
    print(
        f"Test set ({len(test)} rows): precision={precision:.4f} "
        f"recall={recall:.4f} f1={fbeta:.4f}"
    )

    # Slice metrics for every categorical feature, written to one file.
    lines = [
        "Model performance on data slices (test set, 20% hold-out)",
        f"Overall: n={len(test)} precision={precision:.4f} "
        f"recall={recall:.4f} fbeta={fbeta:.4f}",
        "",
    ]
    for feature in CAT_FEATURES:
        slices = performance_on_slices(
            model, test, feature, CAT_FEATURES, encoder, lb, label=LABEL
        )
        lines.append(f"=== {feature} ===")
        for row in slices.itertuples(index=False):
            lines.append(
                f"{feature}={row.value}: n={row.n} "
                f"precision={row.precision:.4f} recall={row.recall:.4f} "
                f"fbeta={row.fbeta:.4f}"
            )
        lines.append("")
    SLICE_OUTPUT.write_text("\n".join(lines))
    print(f"Slice metrics written to {SLICE_OUTPUT}")


if __name__ == "__main__":
    main()
