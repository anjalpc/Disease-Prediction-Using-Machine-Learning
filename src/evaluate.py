import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import cross_val_score, StratifiedKFold

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler

from config import FIGURES_DIR, REPORTS_DIR, RANDOM_STATE


def evaluate_models(models, X_test, y_test, label_encoder):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    results = {}

    for name, model in models.items():
        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(
            y_test,
            y_pred,
            target_names=label_encoder.classes_,
            zero_division=0,
        )

        results[name] = {
            "test_accuracy": accuracy,
            "report": report,
        }

        print(f"\n{name}")
        print(f"Test Accuracy: {accuracy:.4f}")
        print(report)

        report_path = REPORTS_DIR / f"{name.lower().replace(' ', '_')}_report.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(f"{name}\n")
            f.write(f"Test Accuracy: {accuracy:.4f}\n\n")
            f.write(report)

        ConfusionMatrixDisplay.from_estimator(
            model,
            X_test,
            y_test,
            display_labels=label_encoder.classes_,
            xticks_rotation=90,
        )
        plt.title(f"{name} Confusion Matrix")
        plt.tight_layout()

        fig_path = FIGURES_DIR / f"{name.lower().replace(' ', '_')}_confusion_matrix.png"
        plt.savefig(fig_path, dpi=300, bbox_inches="tight")
        plt.close()

    return results


def cross_validate_models(models, X, y, cv_splits=5):
    cv_results = {}
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)

    for name, model in models.items():
        pipeline = ImbPipeline([
            ("oversample", RandomOverSampler(random_state=RANDOM_STATE)),
            ("model", model),
        ])

        scores = cross_val_score(
            pipeline,
            X,
            y,
            cv=cv,
            scoring="accuracy",
            n_jobs=-1,
        )

        cv_results[name] = {
            "cv_mean_accuracy": scores.mean(),
            "cv_std_accuracy": scores.std(),
            "cv_scores": scores,
        }

        print(f"\n{name} Cross-Validation")
        print(f"CV Accuracy: {scores.mean():.4f} ± {scores.std():.4f}")
        print(f"Fold scores: {[round(score, 4) for score in scores]}")

    return cv_results