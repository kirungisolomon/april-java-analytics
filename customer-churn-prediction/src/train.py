from __future__ import annotations

from sklearn.model_selection import train_test_split

from .data_loader import make_demo_data
from .evaluate import classification_metrics
from .model import build_logistic_model, build_random_forest_model


def train() -> None:
    data = make_demo_data()
    X = data.drop(columns=["churn"])
    y = data["churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    models = {
        "logistic_regression": build_logistic_model(),
        "random_forest": build_random_forest_model(),
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        metrics = classification_metrics(model, X_test, y_test)
        print(f"\n{name}")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.3f}")


if __name__ == "__main__":
    train()
