import argparse
import os

import joblib
from dotenv import load_dotenv
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

load_dotenv()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--max-iter",
        type=int,
        default=int(os.getenv("MAX_ITER", "200")),
    )
    args = parser.parse_args()

    X_train, _, y_train, _ = joblib.load("data/splits.joblib")

    max_iter = args.max_iter
    random_seed = int(os.getenv("RANDOM_SEED", "42"))

    # Budujemy potok i trenujemy model
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(random_state=random_seed, max_iter=max_iter)),
        ]
    )
    pipeline.fit(X_train, y_train)

    # Zapisujemy model, by inne skrypty mogły go użyć bez ponownego trenowania
    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, "models/model.joblib")
    print(f"Model wytrenowany (max_iter={max_iter}) i zapisany do models/model.joblib")
