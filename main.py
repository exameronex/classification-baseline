import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def print_metrics(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_score = model.predict_proba(X_test)[:, 1]

    print(name)
    print(f"accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"precision: {precision_score(y_test, y_pred):.4f}")
    print(f"recall:    {recall_score(y_test, y_pred):.4f}")
    print(f"roc_auc:   {roc_auc_score(y_test, y_score):.4f}")
    print()


def main():
    data = load_breast_cancer()

    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target)

    print("Первые строки датасета:")
    print(X.head())
    print()

    print("Распределение классов:")
    print(y.value_counts())
    print()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    logistic_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )

    random_forest = RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        random_state=42,
    )

    logistic_model.fit(X_train, y_train)
    random_forest.fit(X_train, y_train)

    print_metrics("Логистическая регрессия", logistic_model, X_test, y_test)
    print_metrics("Случайный лес", random_forest, X_test, y_test)

    try:
        from catboost import CatBoostClassifier

        catboost_model = CatBoostClassifier(
            iterations=200,
            depth=4,
            learning_rate=0.05,
            loss_function="Logloss",
            random_seed=42,
            verbose=False,
        )

        catboost_model.fit(X_train, y_train)
        print_metrics("CatBoost", catboost_model, X_test, y_test)
    except ImportError:
        print("CatBoost не установлен")


if __name__ == "__main__":
    main()