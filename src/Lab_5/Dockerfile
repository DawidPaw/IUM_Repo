# obraz z pythonem 3.11
FROM python:3.11-slim

# ustawienie katalogu roboczego
WORKDIR /app

# instalacja uv do zarządzania pakietami
RUN pip install --no-cache-dir uv

# kopiowanie zależności
COPY requirements.txt .

# instalacja bibliotek
RUN pip install --no-cache-dir -r requirements.txt

# kopiowanie plików projektu do kontenera
COPY . .

# uruchomienie treningu z logami -u
CMD ["python", "-u", "train.py"]