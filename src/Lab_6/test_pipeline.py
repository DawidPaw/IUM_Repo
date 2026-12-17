from data_prep import load_data, split_data


# test wczytywania danych
def test_load_data():
    X, y = load_data()
    assert len(X) == len(y) and len(X) > 0


# test podziału zbioru
def test_split_data():
    X, y = load_data()
    X_train, X_test, _, _ = split_data(X, y)
    assert len(X_train) + len(X_test) == len(X)





