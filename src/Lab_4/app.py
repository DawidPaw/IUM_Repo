import os, time

msg = os.getenv("GREETING", "Witaj!")
print(msg)

os.makedirs("/data", exist_ok=True)
open("/data/wynik.txt", "w").write(msg)

while True: time.sleep(60)


