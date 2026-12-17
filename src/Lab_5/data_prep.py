import os

from dotenv import load_dotenv
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

# Ładujemy zmienne środowiskowe z pliku .env
load_dotenv()


def load_data():
    # Używamy wbudowanego zbioru Wine z Lab_2
    X, y = load_wine(return_X_y=True)
    return X, y


def split_data(X, y, test_size=None, random_state=None):
    # Jeśli nie podano argumentów, pobieramy je z .env
    if test_size is None:
        test_size = float(os.getenv("TEST_SIZE", "0.2"))
    if random_state is None:
        random_state = int(os.getenv("RANDOM_SEED", "42"))

    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
