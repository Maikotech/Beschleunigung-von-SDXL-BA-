# Bachelorarbeit – gemeinsamer Docker-Container fuer den NVIDIA Jetson

Dieses Projekt erstellt **ein gemeinsames Docker-Image und einen Container direkt auf dem Jetson**. Alle vier BA-Skripte laufen in derselben Python-/CUDA-Umgebung:

- `prompt_uebergabe.py`
- `controlnet_canny.py`
- `sr_realesrgan.py`
- `sr_espcn.py`

Es gibt keinen separaten Prompt-Container.

## Projektstruktur

```text
BA_Jetson_Container/
├── Dockerfile                 # gemeinsames Jetson-Image
├── docker-compose.yml         # genau ein Dienst: jetson
├── requirements-jetson.txt    # Python-Pakete; torch kommt aus NVIDIA-Image
├── .env.example               # JetPack-abhaengiges Basis-Image
├── scripts/                   # die vier BA-Python-Skripte
├── models/                    # Modellgewichte und Hugging-Face-Cache
├── data/                      # Eingabedaten
├── outputs/                   # generierte und skalierte Bilder
└── logs/                      # Logdateien
```

## 1. JetPack-Version auf dem Jetson pruefen

Auf dem Jetson ausfuehren:

```bash
head -n 1 /etc/nv_tegra_release
dpkg-query -W nvidia-jetpack 2>/dev/null || true
```

Das NVIDIA-PyTorch-Image muss zur JetPack-Version des Hosts passen. Der mitgelieferte Standardwert

```text
nvcr.io/nvidia/pytorch:25.06-py3-igpu
```

ist laut NVIDIA fuer **JetPack 6.2** aufgefuehrt. Bei JetPack 6.1, 6.0 oder JetPack 7.x muss ein dazu passendes NVIDIA-Image gewaehlt werden. Die offizielle Zuordnung steht in den [NVIDIA PyTorch for Jetson Release Notes](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform-release-notes/pytorch-jetson-rel.html).

`.env.example` nach `.env` kopieren und `JETSON_BASE_IMAGE` bei Bedarf anpassen:

```bash
cp .env.example .env
nano .env
```

## 2. Skripte ablegen

Die vier vorhandenen Skripte in `scripts/` kopieren. Die Docker-Konfiguration veraendert die Python-Dateien nicht.

```text
scripts/prompt_uebergabe.py
scripts/controlnet_canny.py
scripts/sr_realesrgan.py
scripts/sr_espcn.py
```

Modellgewichte (zum Beispiel `RealESRGAN_x4plus.pth`) nach `models/` legen. Die Verzeichnisse `models/`, `data/`, `outputs/` und `logs/` sind als Volumes eingebunden und bleiben daher auch nach einem Container-Neustart erhalten.

## 3. Container bauen und starten

Voraussetzung ist eine auf dem Jetson funktionierende Docker-Installation inklusive NVIDIA Container Runtime. Pruefen:

```bash
docker --version
docker info | grep -i runtime
```

Anschliessend im Projektverzeichnis:

```bash
docker compose up -d --build
```

Der Container heisst `ba-jetson` und bleibt aktiv. Eine Shell darin oeffnen:

```bash
docker compose exec jetson bash
```

## 4. Skripte innerhalb desselben Containers starten

In der Container-Shell koennen die Skripte direkt gestartet werden:

```bash
python3 scripts/prompt_uebergabe.py
python3 scripts/controlnet_canny.py
python3 scripts/sr_realesrgan.py
python3 scripts/sr_espcn.py
```

Jeder Befehl startet das jeweilige Skript im Vordergrund. Soll ein Flask-Dienst gestartet werden, waehrend das Terminal normal laufen soll:

```bash
nohup python3 scripts/controlnet_canny.py > logs/controlnet_canny.log 2>&1 &
```

Fuer den ESPCN-Vergleich `sr_realesrgan.py` durch `sr_espcn.py` ersetzen. **Real-ESRGAN und ESPCN sind hier als alternative SR-Dienste gedacht.** Beide sollten nur gleichzeitig laufen, wenn sie in den Skripten unterschiedliche Ports verwenden.
--> Sonst nicht gleichzeitig Starten !!

Logs live ansehen:

```bash
tail -f logs/controlnet_canny.log
tail -f logs/sr_realesrgan.log
```

Prozesse mit `jobs -l` anzeigen und mit `kill <PID>` beenden. Alternativ den gesamten Container stoppen:

```bash
docker compose down
```

## 5. GPU und Imports pruefen

Nach dem Start in einem zweiten Terminal auf dem Jetson:

```bash
docker compose exec jetson python3 -c "import torch; print('Torch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'nicht verfuegbar')"
```

Importtest der zentralen Pakete:

```bash
docker compose exec jetson python3 -c "import cv2, diffusers, flask, basicsr, realesrgan; print('Imports OK')"
```

## Technische Hinweise

- **PyTorch und torchvision werden nicht via pip installiert.** Sie kommen aus dem NVIDIA-Jetson-Image, damit sie zur CUDA-/JetPack-Umgebung passen.
- NumPy ist auf `1.26.4` festgelegt, um Konflikte mit aelteren BasicSR-/Real-ESRGAN-Komponenten und NumPy 2 zu vermeiden.
- Fuer BasicSR wird `basicsr-fixed` statt des unveraenderten `basicsr` installiert. Das adressiert unter anderem den entfernten Importpfad `torchvision.transforms.functional_tensor`, der bei aktuellen torchvision-Versionen sonst zu einem Importfehler fuehren kann.
- Real-ESRGAN wird ohne automatische Neuinstallation seiner Abhaengigkeiten eingebunden. So wird verhindert, dass pip eine eigene PyTorch-/torchvision-Abhaengigkeitskette nachinstalliert.
- `network_mode: host` stellt die Host-Netzwerkumgebung des Jetson bereit. Flask-Server sollten auf `0.0.0.0` und den in den Skripten konfigurierten Ports lauschen. Lokale Requests koennen ueber `127.0.0.1` laufen.

