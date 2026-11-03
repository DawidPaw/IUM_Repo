import joblib
from sklearn.metrics import accuracy_score, classification_report
from data_prep import load_data, split_data

if __name__ == "__main__":
    # Ładujemy dane testowe
    X, y = load_data()
    _, X_test, _, y_test = split_data(X, y)

    # Wczytujemy przetrenowany wcześniej model
    model = joblib.load("models/model.joblib")

    # Ewaluacja na danych testowych
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    raport = classification_report(y_test, y_pred)

    wynik = f"Accuracy: {acc:.4f}\n\nRaport klasyfikacji:\n{raport}"
    print(wynik)

    # Zapis do pliku
    with open("wyniki.txt", "w", encoding="utf-8") as f:
        f.write(wynik)
    print("Zapisano wyniki do pliku wyniki.txt")



    