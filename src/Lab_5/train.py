import os

import joblib
from dotenv import load_dotenv
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_prep import load_data, split_data

load_dotenv()

if __name__ == "__main__":
    X, y = load_data()
    X_train, _, y_train, _ = split_data(X, y)

    max_iter = int(os.getenv("MAX_ITER", "200"))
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
    print("Model wytrenowany i zapisany do models/model.joblib")
