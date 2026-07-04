# Axis 214 PTZ Anti-Drone

Este projeto valida uma alternativa ao uso da OAK no protótipo anti-drone: usar uma câmera **AXIS 214 PTZ** como câmera IP com controle Pan/Tilt/Zoom e executar a inferência no computador/Raspberry Pi.

A versão atual validada usa:

- Câmera: **AXIS 214 PTZ**
- Conexão: **Ethernet direta**
- Stream: **MJPEG HTTP**
- Modelo: `model_float32.onnx`
- Labels: `labels.txt`
- Controle: **PD/PID estrutural**, com `Ki = 0` por padrão
- Preview: servidor HTTP local em `:8080`
- Script principal: `axis_autotrack_pid.py`

> Observação: o modelo não é versionado neste repositório. Coloque `model_float32.onnx` na raiz do projeto antes de executar.

---

## 1. Estrutura esperada

## Estrutura do projeto

  ```text
    .
    ├── README.md
    ├── requirements.txt
    ├── configs/
    │   └── classifier_baseline.txt
    ├── docs/
    │   ├── validacoes_axis_pid.md
    │   └── axis-214-ptz--users-manual-en-US-37630.pdf
    ├── models/
    │   ├── classifier/
    │   │   ├── labels.txt
    │   │   └── model_float32.onnx   # não versionado
    │   └── yolo/                    # reservado para branch YOLO
    ├── src/
    │   ├── classifier/
    │   │   ├── axis_autotrack_pid.py
    │   │   ├── axis_autotrack_continuous.py
    │   │   ├── axis_autotrack_tracker.py
    │   │   ├── axis_autotrack_step.py
    │   │   ├── axis_contour_onnx.py
    │   │   └── webcam_contour_onnx.py
    │   ├── tools/
    │   │   └── test_axis_stream.py
    │   └── yolo/                    # reservado para branch YOLO
    └── logs/                        # ignorado pelo Git
  ```

---

## 2. Hardware necessário

- AXIS 214 PTZ
- Fonte de alimentação da câmera
- Cabo Ethernet
- PC Linux ou Raspberry Pi
- Modelo ONNX e `labels.txt`

A câmera não depende de roteador para os testes. A configuração validada usa conexão direta:

  ```text
    PC/Raspberry  ← cabo Ethernet →  AXIS 214 PTZ
  ```

---

## 3. Configuração de rede direta

A Axis usada nos testes está em:

  ```text
    Axis IP: 192.168.0.20
  ```

No PC Linux usado nos testes, a interface Ethernet era:

  ```text
    enp8s0
  ```

Configure o PC para a mesma rede:

  ```bash
    sudo ip addr flush dev enp8s0
    sudo ip addr add 192.168.0.10/24 dev enp8s0
    sudo ip link set enp8s0 up
  ```

Teste comunicação:

  ```bash
    ping -c 4 192.168.0.20
  ```

Resultado esperado:

  ```text
    4 packets transmitted, 4 received, 0% packet loss
  ```

### Raspberry Pi

Na Raspberry, a interface costuma ser `eth0`:

  ```bash
    sudo ip addr flush dev eth0
    sudo ip addr add 192.168.0.10/24 dev eth0
    sudo ip link set eth0 up

    ping -c 4 192.168.0.20
  ```

---

## 4. Acesso inicial à câmera

Abra no navegador:

  ```text
    http://192.168.0.20
  ```

Na interface Live View, valide:

- A imagem aparece.
- Os controles PTZ aparecem.
- Pan/Tilt/Zoom funcionam manualmente.

Se a câmera não responder, descubra o IP com:

  ```bash
    sudo nmap -sn -e enp8s0 192.168.0.0/24
  ```

A câmera Axis encontrada nos testes apareceu como:

  ```text
    192.168.0.20
    MAC: 00:40:8C:FD:E9:26
  ```

---

## 5. Testes diretos do stream

### JPEG único

Abra no navegador:

  ```text
    http://192.168.0.20/axis-cgi/jpg/image.cgi?resolution=CIF
  ```

### MJPEG

Abra no navegador ou VLC:

  ```text
    http://192.168.0.20/axis-cgi/mjpg/video.cgi?resolution=CIF
  ```

Este foi o stream escolhido como padrão porque apresentou menor delay perceptível nos testes.

### RTSP/MPEG-4

Também funcionou, mas apresentou mais atraso:

  ```text
    rtsp://192.168.0.20/mpeg4/media.amp
  ```

---

## 6. Teste manual do PTZ por URL

Use valores pequenos no início:

  ```text
    http://192.168.0.20/axis-cgi/com/ptz.cgi?continuouspantiltmove=10,0
  ```

Parar:

  ```text
    http://192.168.0.20/axis-cgi/com/ptz.cgi?continuouspantiltmove=0,0
  ```

Outros testes:

  ```text
    http://192.168.0.20/axis-cgi/com/ptz.cgi?continuouspantiltmove=-10,0
    http://192.168.0.20/axis-cgi/com/ptz.cgi?continuouspantiltmove=0,10
    http://192.168.0.20/axis-cgi/com/ptz.cgi?continuouspantiltmove=0,-10
  ```

Durante os testes, a câmera precisou de reinicialização uma vez porque o movimento para um dos lados parou de responder. Após reiniciar a câmera, o PTZ voltou ao comportamento normal.

---

## 7. Preparação do ambiente Python

  ```bash
    python3 -m venv .venv
    source .venv/bin/activate

    pip install --upgrade pip
    pip install -r requirements.txt
  ```

Confirme os arquivos do modelo:

  ```bash
    ls -lh models/classifier/model_float32.onnx models/classifier/labels.txt
  ```

O `labels.txt` precisa conter a classe:

  ```text
    drone
  ```

---

## 8. Execução principal

A configuração validada já está definida como padrão em `axis_autotrack_pid.py`.

Execute:

  ```bash
    python3 src/classifier/axis_autotrack_pid.py
  ```

Abra o preview:

  ```text
    http://127.0.0.1:8080
  ```

Se estiver rodando na Raspberry, abra no PC:

  ```text
    http://IP_DA_RASPBERRY:8080
  ```

---

## 9. Execução com log CSV

Para gerar um teste de 60 segundos:

  ```bash
    python3 src/classifier/axis_autotrack_pid.py \
      --duration 60 \
      --log-csv logs/axis_pid_test.csv
  ```

Principais colunas do CSV:

| Coluna | Significado |
|---|---|
| `status` | `No drone`, `DRONE DETECTED`, `TRACKING`, `DRONE HOLD` |
| `source` | origem da medição: `detected`, `tracking`, `hold`, `none` |
| `score` | confiança do modelo para a caixa usada |
| `error_x`, `error_y` | erro normalizado em relação ao centro da imagem |
| `pan_request`, `tilt_request` | velocidade calculada pelo controle |
| `pan_sent`, `tilt_sent` | último comando enviado à Axis |
| `tracker_match` | score do template tracker |
| `tracker_model` | revalidação do tracker pelo modelo |

---

## 10. Configuração validada embutida

A versão atual foi congelada com a seguinte configuração conceitual:

```text
Axis IP: 192.168.0.20
Stream: MJPEG / CIF
Modelo: model_float32.onnx
Labels: labels.txt

conf: 0.94
confirm-frames: 5

tracker-min-score: 0.80
tracker-revalidate-conf: 0.94
tracker-revalidate-seconds: 0.85

deadzone-x: 0.22
deadzone-y: 0.22

invert-pan: False
invert-tilt: True

PD/PID:
Kp X: 85
Ki X: 0
Kd X: 12

Kp Y: 70
Ki Y: 0
Kd Y: 9
```

Na prática, o controle está rodando como **PD**, porque `Ki = 0`.

---

## 11. Comandos úteis

### Rodar com log

  ```bash
    python3 src/classifier/axis_autotrack_pid.py \
      --duration 60 \
      --log-csv logs/axis_pid_01.csv
  ```

### Mostrar candidatos

A exibição de candidatos fica desativada por padrão. Para habilitar:

  ```bash
    python3 axis_autotrack_pid.py --show-candidates
  ```

### Testar outro ganho PD

  ```bash
    python3 src/classifier/axis_autotrack_pid.py \
      --pid-kp-x 95 \
      --pid-kd-x 14 \
      --duration 60 \
      --log-csv logs/axis_pid_pan_test.csv
  ```

### Desligar preview HTTP

  ```bash
    python3 src/classifier/axis_autotrack_pid.py --no-http-preview
  ```

---

## 12. Observações importantes

- Não mover a câmera manualmente durante testes automáticos.
- Não usar `--invert-pan` na câmera testada.
- Usar `--invert-tilt` por padrão.
- O sistema não move a câmera durante `DRONE HOLD`; HOLD é apenas visualização.
- Se o tracker revalidar com score baixo, ele deve resetar e parar a câmera.
- Se a câmera parar de girar para algum lado, reinicie a Axis antes de concluir que o código está errado.
- O modelo ONNX atual é um classificador aplicado sobre candidatos por movimento/contorno; não é equivalente a YOLO.

---

## 13. Próxima etapa recomendada

Antes de migrar para Raspberry, testar uma versão com **YOLOv8-nano** no PC usando o mesmo stream MJPEG da Axis.

Objetivo:

```text
Axis MJPEG
↓
YOLOv8-nano detecta caixas diretamente
↓
Tracker opcional
↓
Controle PD/PID usa a caixa do YOLO
```

Comparar com a versão atual:

- FPS
- delay
- estabilidade da caixa
- falsos positivos percebidos
- tempo de tracking
- qualidade da centralização
- uso de CPU/GPU


# Raspberry Pi deployment

  ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    pip install --upgrade pip
    pip install -r requirements.txt

    python3 webcam_contour_onnx.py \
      --model model_float32.onnx \
      --labels labels.txt \
      --camera 0 \
      --width 320 \
      --height 240 \
      --conf 0.95 \
      --confirm-frames 2 \
      --hold-seconds 1.5 \
      --http-preview \
      --no-display
  ```

Open `http://RASPBERRY_IP:8080` in a browser to see the annotated preview.
