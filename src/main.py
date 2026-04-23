from data_loader import load_data
from preprocess import preprocess_data
from train import train_models
from evaluate import evaluate_models, cross_validate_models


def main():
    df = load_data()

    print("\nDataset shape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nNumber of classes:")
    print(df.iloc[:, -1].nunique())

    print("\nClass distribution:")
    print(df.iloc[:, -1].value_counts())

    print("\nMissing values per column:")
    print(df.isnull().sum())

    X_train, X_test, y_train, y_test, label_encoder = preprocess_data(df)
    trained_models = train_models(X_train, y_train)

    print("\n=== Test Set Evaluation ===")
    test_results = evaluate_models(trained_models, X_test, y_test, label_encoder)

    X_all = df.iloc[:, :-1]
    y_all = df.iloc[:, -1]
    y_all_encoded = label_encoder.transform(y_all)

    print("\n=== Cross-Validation Evaluation ===")
    cv_results = cross_validate_models(trained_models, X_all, y_all_encoded)

    print("\n=== Final Test Summary ===")
    for model_name, metrics in test_results.items():
        print(f"{model_name}: {metrics['test_accuracy']:.4f}")

    print("\n=== Final CV Summary ===")
    for model_name, metrics in cv_results.items():
        print(
            f"{model_name}: "
            f"{metrics['cv_mean_accuracy']:.4f} ± {metrics['cv_std_accuracy']:.4f}"
        )


if __name__ == "__main__":
    main()