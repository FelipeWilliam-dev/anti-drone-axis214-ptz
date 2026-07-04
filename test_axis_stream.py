import cv2
import time

url = "http://192.168.0.20/axis-cgi/mjpg/video.cgi?resolution=CIF"

cap = cv2.VideoCapture(url)

if not cap.isOpened():
    raise SystemExit("Não consegui abrir o stream da Axis no OpenCV.")

last = time.time()
frames = 0

while True:
    ok, frame = cap.read()
    if not ok:
        print("Falha ao ler frame.")
        break

    frames += 1
    now = time.time()

    if now - last >= 1:
        print(f"FPS aproximado: {frames}")
        frames = 0
        last = now

    cv2.imshow("Axis 214 PTZ - OpenCV", frame)

    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
        break

cap.release()
cv2.destroyAllWindows()
