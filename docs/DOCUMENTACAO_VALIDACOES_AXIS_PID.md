# Documentação do Caminho de Validação — Axis PTZ antes do PID

Este documento descreve a sequência de validações realizadas antes de chegar ao controle PD/PID da câmera AXIS 214 PTZ no projeto anti-drone.

O objetivo desta documentação é permitir que outros desenvolvedores reproduzam o mesmo método antes de alterar ganhos PID, trocar modelo ou migrar para Raspberry Pi.

---

## 1. Objetivo da fase

A fase não tinha como objetivo validar o treinamento do modelo contra todos os falsos positivos possíveis.

O objetivo era validar a integração:

```text
AXIS 214 PTZ
↓
stream de vídeo
↓
OpenCV/modelo
↓
tracker
↓
comando PTZ
↓
centralização automática
```

A validação do modelo em si — dataset, treinamento, classes negativas, generalização contra pássaros, aviões, árvores, bandeiras etc. — pertence à etapa de treinamento/avaliação do modelo, não à etapa de integração PTZ.

Nesta fase, as perguntas principais foram:

```text
A câmera entrega vídeo com baixo delay?
O Python consegue ler o stream?
O modelo roda em tempo real no PC?
O sistema consegue transformar uma caixa detectada em comando PTZ?
A Axis responde aos comandos externos?
O tracker mantém o alvo entre detecções?
O controle move no sentido correto?
A câmera para quando perde medição confiável?
```

---

## 2. Validação 1 — conexão direta PC ↔ Axis

### Configuração testada

```text
PC Linux  ← Ethernet direta →  AXIS 214 PTZ
```

A interface Ethernet no PC foi configurada como:

```bash
sudo ip addr flush dev enp8s0
sudo ip addr add 192.168.0.10/24 dev enp8s0
sudo ip link set enp8s0 up
```

A Axis foi encontrada em:

```text
192.168.0.20
MAC: 00:40:8C:FD:E9:26
```

Teste:

```bash
ping -c 4 192.168.0.20
```

Resultado esperado:

```text
0% packet loss
```

### Critério de aprovação

- Ping responde.
- Interface web abre em `http://192.168.0.20`.
- Live View funciona.

---

## 3. Validação 2 — Live View e PTZ manual

Na interface web da Axis foram validados:

- imagem ao vivo;
- controles manuais de pan;
- controles manuais de tilt;
- zoom;
- resposta mecânica da câmera.

### Critério de aprovação

A câmera deve se mover corretamente pela interface Live View antes de qualquer automação por Python.

---

## 4. Validação 3 — streams disponíveis

Foram testados três acessos:

### JPEG

```text
http://192.168.0.20/axis-cgi/jpg/image.cgi?resolution=CIF
```

### MJPEG

```text
http://192.168.0.20/axis-cgi/mjpg/video.cgi?resolution=CIF
```

### RTSP/MPEG-4

```text
rtsp://192.168.0.20/mpeg4/media.amp
```

### Resultado

- JPEG funcionou.
- MJPEG funcionou sem delay perceptível.
- RTSP funcionou, mas apresentou atraso perceptível em relação ao MJPEG.

### Decisão

Manter **MJPEG** como padrão.

### Critério de aprovação

O stream precisa abrir no navegador/VLC e depois no OpenCV.

---

## 5. Validação 4 — leitura do stream via OpenCV

Foi usado `test_axis_stream.py` para validar:

```text
Axis MJPEG
↓
OpenCV VideoCapture
↓
janela/preview com FPS
```

### Critério de aprovação

- OpenCV abre a URL MJPEG.
- Frames são lidos continuamente.
- FPS fica estável.
- Não há delay perceptível relevante.

---

## 6. Validação 5 — adaptação do classificador para câmera IP

O script original esperava webcam local:

```bash
--camera 0
```

A adaptação permitiu usar URL:

```bash
--camera "http://192.168.0.20/axis-cgi/mjpg/video.cgi?resolution=CIF"
```

Essa etapa gerou `axis_contour_onnx.py`/derivados com suporte a câmera IP.

### Critério de aprovação

- Modelo ONNX carrega.
- `labels.txt` é lido.
- Stream da Axis é processado.
- Preview HTTP mostra anotações.
- Classificação funciona usando o vídeo da Axis.

---

## 7. Validação 6 — comparação MJPEG vs RTSP

Foram testados MJPEG e RTSP com o mesmo script.

### Resultado observado

```text
MJPEG: sem delay perceptível
RTSP: atraso de movimentação
FPS: semelhante nos dois
```

### Decisão

Manter MJPEG como padrão.

---

## 8. Validação 7 — controle PTZ por URL

Foram testados comandos diretos:

```text
http://192.168.0.20/axis-cgi/com/ptz.cgi?continuouspantiltmove=5,0
http://192.168.0.20/axis-cgi/com/ptz.cgi?continuouspantiltmove=-5,0
http://192.168.0.20/axis-cgi/com/ptz.cgi?continuouspantiltmove=0,5
http://192.168.0.20/axis-cgi/com/ptz.cgi?continuouspantiltmove=0,-5
http://192.168.0.20/axis-cgi/com/ptz.cgi?continuouspantiltmove=0,0
```

### Observação importante

Em um momento, a câmera parou de responder corretamente para um lado. O comando HTTP direto também falhava. Após reiniciar a Axis, o movimento voltou ao normal.

### Decisão

- Não usar `--invert-pan`.
- Usar `--invert-tilt`.
- Se a câmera não girar para algum lado, reiniciar a Axis antes de alterar código.

---

## 9. Validação 8 — controle proporcional por passos

Foi criada uma versão de rastreamento por passos:

```text
detecta drone
↓
calcula erro em relação ao centro
↓
move por poucos milissegundos
↓
para
↓
espera estabilizar
↓
detecta novamente
```

Arquivo relacionado:

```text
axis_autotrack_step.py
```

### Objetivo

Evitar que o movimento da própria câmera gerasse muitos falsos candidatos, já que o pipeline inicial usava subtração de fundo/contornos.

### Critério de aprovação

- Quando detecta, a câmera tenta recentralizar.
- Movimento não fica contínuo/descontrolado.
- A câmera para ao perder alvo.

---

## 10. Validação 9 — adição de tracker leve

Foi criada uma versão com tracker por template matching:

```text
detecção inicial
↓
cria template do alvo
↓
procura região semelhante em frames seguintes
↓
revalida periodicamente com o modelo
```

Arquivo relacionado:

```text
axis_autotrack_tracker.py
```

### Objetivo

Evitar depender de uma nova detecção em todos os frames.

### Parâmetros que se estabilizaram

```text
tracker-min-score: 0.80
tracker-revalidate-conf: 0.94
tracker-revalidate-seconds: 0.85
```

### Critério de aprovação

- O tracker mantém o alvo entre detecções.
- Se a revalidação pelo modelo for baixa, o tracker é resetado.
- A câmera para ao perder alvo.

---

## 11. Validação 10 — controle proporcional contínuo

Foi criada uma versão contínua:

```text
detecção/tracking ativo
↓
calcula erro_x e erro_y
↓
envia velocidade pan/tilt proporcional
↓
para ao centralizar ou perder alvo
```

Arquivo relacionado:

```text
axis_autotrack_continuous.py
```

### Ajustes importantes

- Não mover durante `DRONE HOLD`.
- Resetar tracker em revalidação baixa.
- Aumentar timeout dos comandos PTZ.
- Adicionar parada forçada no início/final do script.

### Baseline antes do PID

```text
conf: 0.94
confirm-frames: 5
deadzone-x: 0.22
deadzone-y: 0.22
tracker-min-score: 0.80
tracker-revalidate-conf: 0.94
invert-tilt: True
invert-pan: False
```

---

## 12. Validação 11 — telemetria CSV

Foi adicionada gravação de CSV com:

```text
time_s
fps
status
source
score
error_x
error_y
pan_request
tilt_request
pan_sent
tilt_sent
tracker_match
tracker_model
```

### Objetivo

Permitir avaliar:

- redução do erro;
- direção dos comandos;
- score do modelo;
- estabilidade do tracker;
- tempo em `No drone`, `DRONE DETECTED`, `TRACKING`, `HOLD`;
- se a câmera move quando não deveria.

### Critério de aprovação

Gerar CSV com duração controlada:

```bash
python3 axis_autotrack_continuous.py \
  --duration 60 \
  --log-csv logs/axis_test.csv
```

---

## 13. Validação 12 — teste positivo com drone

Foram feitos testes segurando o drone e simulando movimento.

Resultados esperados:

```text
DRONE DETECTED aparece
TRACKING aparece
câmera tenta centralizar
score fica alto
tracker_match fica acima do limite
```

### Resultado

O sistema detectou e acompanhou o drone. A câmera tentou centralizar o alvo. A validação positiva passou.

---

## 14. Validação 13 — teste negativo com movimento humano

Foi realizado um teste sem drone, com parte do corpo no campo de visão e movimento humano enquanto o operador digitava.

Resultado observado:

```text
DRONE DETECTED: 0
TRACKING: 0
DRONE HOLD: 0
No drone: 100%
PTZ move: 0
```

### Interpretação

O sistema não moveu a câmera indevidamente em um cenário negativo com movimento.

### Critério de aprovação

- Nenhum `accepted_count`.
- Nenhum `TRACKING`.
- Nenhum comando PTZ real.

---

## 15. Validação 14 — criação da versão PID/PD

Foi criada a versão:

```text
axis_autotrack_pid.py
```

O controlador implementa estrutura PID, mas o integral ficou desligado:

```text
Ki X = 0
Ki Y = 0
```

Na prática, o controle validado é **PD**.

### PID inicial

```text
Kp X: 70
Kd X: 8
Kp Y: 60
Kd Y: 6
Ki: 0
```

### Resultado

Funcionou de forma conservadora.

---

## 16. Validação 15 — ajuste de Kp

Foi testado:

```text
Kp X: 85
Kd X: 8
Kp Y: 70
Kd Y: 6
```

### Resultado

O erro médio diminuiu e a centralização melhorou.

### Decisão

Aumentar Kp foi aprovado.

---

## 17. Validação 16 — ajuste de Kd

Foi testado:

```text
Kp X: 85
Kd X: 12
Kp Y: 70
Kd Y: 9
```

### Resultado

Comparado ao Kd menor, a câmera centralizou melhor com menos comandos fortes.

### Decisão

Kd maior aprovado.

---

## 18. Validação 17 — teste de estresse

O drone foi movido de canto a canto.

### Resultado observado

- O eixo vertical ficou muito bom.
- O eixo horizontal sofreu mais, como esperado.
- O controle não saturou `ptz-max-speed`.
- A câmera não descontrolou.
- O tracker e a detecção continuaram com scores aceitáveis.

### Decisão

Baseline PD aprovado.

---

## 19. Configuração final aprovada no PC

```text
Stream: MJPEG
Camera URL: http://192.168.0.20/axis-cgi/mjpg/video.cgi?resolution=CIF

conf: 0.94
confirm-frames: 5

tracker-min-score: 0.80
tracker-revalidate-conf: 0.94
tracker-revalidate-seconds: 0.85

deadzone-x: 0.22
deadzone-y: 0.22

invert-pan: False
invert-tilt: True

PD:
Kp X: 85
Ki X: 0
Kd X: 12

Kp Y: 70
Ki Y: 0
Kd Y: 9
```

Comando atual simplificado:

```bash
python3 axis_autotrack_pid.py
```

Com log:

```bash
python3 axis_autotrack_pid.py \
  --duration 60 \
  --log-csv logs/axis_pid_test.csv
```

---

## 20. Critérios antes de avançar para Raspberry

Antes de migrar para a Raspberry, a versão PC deve cumprir:

```text
conexão direta OK
MJPEG OK
modelo OK
tracker OK
PTZ por URL OK
movimento no sentido correto
sem movimento indevido no negativo
PD estável no positivo
log CSV gerado corretamente
```

Todos esses pontos foram validados.

---

## 21. Próximo passo recomendado: testar YOLOv8-nano antes da Raspberry

Antes de migrar para Raspberry, faz sentido testar o YOLOv8-nano no PC, porque ele pode substituir a etapa:

```text
contornos + classificador ONNX
```

por:

```text
detecção direta de caixas por YOLO
```

Arquitetura esperada:

```text
Axis MJPEG
↓
YOLOv8-nano detecta drone
↓
melhor caixa é enviada ao tracker/controle
↓
PD/PID move Axis
```

Comparar:

| Item | Pipeline atual | YOLOv8-nano |
|---|---|---|
| Geração de caixa | contorno/movimento | detector direto |
| Classificação | classificador ONNX | YOLO |
| Robustez com câmera em movimento | limitada | potencialmente melhor |
| Custo computacional | baixo/médio | depende do backend |
| Qualidade da caixa | depende do contorno | tende a ser melhor |

Métricas para comparação:

```text
FPS
delay
tempo em tracking
tempo em no drone
erro_x/erro_y
comandos PTZ
qualidade visual da caixa
uso de CPU/GPU
```

Apenas depois dessa comparação faz sentido decidir qual pipeline levar para Raspberry.
