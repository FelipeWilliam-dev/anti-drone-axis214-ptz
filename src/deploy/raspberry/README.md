# Raspberry Pi YOLO Deploy

Versão de deploy para Raspberry Pi usando YOLO exportado para ONNX.

## Objetivo

Rodar o pipeline Axis + YOLO + PD/PTZ sem depender de:

- Ultralytics
- Torch
- Torchvision
- CUDA/NVIDIA

Modelo esperado:

```text
models/yolo/yolov8n_drone.onnx
```

## Dependências recomendadas na Raspberry

Preferir OpenCV e NumPy via `apt`, evitando wheels grandes via `pip`:

```bash
sudo apt update
sudo apt install python3-opencv python3-numpy
```

Depois criar a venv com acesso aos pacotes do sistema:

```bash
python3 -m venv .venv --system-site-packages
source .venv/bin/activate
```

## Rede direta Raspberry Pi ↔ Axis

```bash
sudo ip addr flush dev eth0
sudo ip addr add 192.168.0.10/24 dev eth0
sudo ip link set eth0 up

ping -c 4 192.168.0.20
```

## Primeiro teste sem mover a câmera

```bash
python src/deploy/raspberry/axis_autotrack_yolo_rpi_onnx.py \
  --duration 60 \
  --log-csv logs/rpi_onnx_dryrun_01.csv
```

Preview:

```text
http://IP_DA_RASPBERRY:8080
```

## Teste com PTZ habilitado

  ```bash
    python src/deploy/raspberry/axis_autotrack_yolo_rpi_onnx.py \
      --enable-ptz \
      --duration 60 \
      --log-csv logs/rpi_onnx_ptz_01.csv
  ```

## Defaults do deploy

  ```text
    Axis IP: 192.168.0.20
    Stream: MJPEG CIF fps=15
    Modelo: models/yolo/yolov8n_drone.onnx
    conf: 0.70
    infer-interval: 0.10
    preview-fps: 8
    preview-quality: 60
    deadzone-x/y: 0.05

    Kp X: 95
    Ki X: 0
    Kd X: 12

    Kp Y: 80
    Ki Y: 0
    Kd Y: 9
  ```