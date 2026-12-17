import argparse
import json
import sys

import joblib
from sklearn.metrics import accuracy_score, classification_report

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-accuracy", type=float, default=0.9)
    args = parser.parse_args()

    _, X_test, _, y_test = joblib.load("data/splits.joblib")
    model = joblib.load("models/model.joblib")

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    raport = classification_report(y_test, y_pred)

    wynik = f"Accuracy: {acc:.4f}\n\nRaport klasyfikacji:\n{raport}"
    print(wynik)

    with open("wyniki.txt", "w", encoding="utf-8") as f:
        f.write(wynik)

    metrics = {
        "accuracy": round(acc, 4),
        "min_accuracy": args.min_accuracy,
        "test_samples": len(y_test),
    }
    with open("metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    if acc < args.min_accuracy:
        print(f"Błąd: accuracy {acc:.4f} poniżej progu {args.min_accuracy}")
        sys.exit(1)
