import pytest
import numpy as np
from src.Lab_3.data_prep import load_data, split_data

def test_split_sizes():
    # Sprawdzamy czy zbiór testowy ma oczekiwane 20% (test_size=0.2)
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2)
    oczekiwany_rozmiar = int(len(X) * 0.2)
    assert len(X_test) == pytest.approx(oczekiwany_rozmiar, abs=1)

def test_total_size():
    # Sprawdzamy czy przy podziale nie zgubiliśmy żadnych danych
    X, y = load_data()
    X_train, X_test, _, _ = split_data(X, y)
    assert len(X_train) + len(X_test) == len(X)

def test_empty_input():
    # Sprawdzamy czy program zgłosi błąd dla pustych wejść
    X_empty = np.array([])
    y_empty = np.array([])
    with pytest.raises(ValueError):
        split_data(X_empty, y_empty, test_size=0.2)


