# Kumoverse

Die Planung steht in `docs/ARCHITECTURE.md` und `docs/DESIGN.md`.

## NVIDIA Kumo

Quelle: [Overview | NVIDIA Kumo](https://docs.nvidia.com/sdgm/about-nvidia-kumo/overview). Der folgende Text ist ihrer, nicht unsere Messung.

> What Is NVIDIA Kumo?
>
> NVIDIA Kumo is a family of open models and accelerated libraries for tabular, relational, and time-series data.
>
> It brings the latest model architectures to structured data, including foundation models, in-context learning, and graph neural networks, enabling teams to get better accuracy than traditional approaches like boosted trees and MLPs.
>
> All models and libraries are fully open. Practitioners can download any of the pretrained foundation models from Hugging Face to get started quickly. Engineers and researchers can use Kumo Engine to fine-tune or train their own models on large-scale structured data.
>
> Kumo Foundation Models
>
> Kumo has four pretrained foundation models that deliver great out-of-the-box performance. Because Kumo Tabular and Kumo Relational are trained using millions of datasets simulated with structural causal models, they outperform traditional ML when your training data is messy and sparse.
>
> For example, Kumo Tabular is about 3× faster at inference and more accurate than tuned and ensembled LightGBM on BeyondArena, which contains 142 datasets from a variety of different domains.

## Wo es liegt

Die Quellen liegen auf dieser Maschine. Git führt sie nicht. NVIDIA kann die Remotes löschen, die Dateien hier bleiben. Eine neue Maschine hat sie nicht, bis `mirrors/` und `/var/kumoverse-weights` dorthin kopiert sind.

| Urteil | Code | Veröffentlichung |
|---|---|---|
| Tabular | `mirrors/structured-data-models` | `published/tabular`, Revision `v1.0.1` |
| Relational | derselbe Spiegel | `published/relational`, Revision `v1.0.1` |
| Forecast | `mirrors/Kumo-TS/Kumo-Forecast` | `published/forecast`, Checkpoint `run8_best_model_cr.pt` |
| Anomaly | `mirrors/Kumo-TS/Kumo-Anomaly` | `published/anomaly`, Datei `final_model.pth` |
| Forecast-Backbone | lädt Forecast selbst | `published/forecast-backbone`, `AutonLab/MOMENT-1-large` |
| Relational-Sampler | `pyg-lib` | `wheels/`, eine Datei je Torch- und CUDA-Build |

`weights/published` und `weights/trained` zeigen auf `/var/kumoverse-weights/published` und `/var/kumoverse-weights/trained`. Die Workspace-Quota hat die Bytes nicht gefasst. `/var` ist das Overlay des Containers. Ein neuer Pod hat es nicht. Gesichert ist der Stand erst, wenn `/var/kumoverse-weights` an einem Ort liegt, den wir halten. Forecast liest das Backbone aus dem Hugging-Face-Cache `/var/hf-cache/hub`. `published/forecast-backbone` ist die Kopie, aus der dieser Cache neu gelegt wird.

## Installieren

Das Image ist `vishva123/cuda-12.6-pytorch-2.11-runpod`, mit Python 3.12 und torch `2.11.0+cu126`. Es trägt auch xLSTM. Torch wird nicht installiert. Die Pakete stehen im Extra `kumoverse` der `pyproject.toml` im Root, mit Begründung der Abweichungen von NVIDIAs Pins. Der NVIDIA-Code wird nicht installiert, er liegt auf `PYTHONPATH`.

Das Python des Images ist extern verwaltet. `pyg-lib` liegt deshalb in einer Umgebung, die Torch aus dem Image erbt:

```bash
uv venv --system-site-packages --python /usr/bin/python3 .venv-kumoverse
uv pip install --python .venv-kumoverse/bin/python --no-deps orion/models/kumoverse/wheels/pyg_lib-0.7.0+pt211cu126-*.whl
```

Der Lauf:

```bash
PYTHONPATH=$PWD:$PWD/orion/models/kumoverse/mirrors/structured-data-models HF_HUB_OFFLINE=1 HF_HUB_CACHE=/var/hf-cache/hub \
  .venv-kumoverse/bin/python -u -m orion.models.kumoverse.run.first
```

Ein anderes Torch braucht ein anderes `pyg-lib`-Wheel. Der Index steht in `pins.toml`. `mirrors/kumo-engine` ist der Trainer, kein fünftes Urteil. Die Adapter `tabular/`, `relational/`, `forecast/`, `anomaly/` ändern den NVIDIA-Baum nicht. Die Pins stehen in `pins.toml`.

`published/` ist der Pin und wird bei einem Update ersetzt. `trained/<urteil>/` nimmt ein eigenes Training auf. Der Dateiname nennt den Schnitt der Daten. `trained/` ist leer.

## Aktualisieren

Die Klone sind flach. Im jeweiligen Spiegel:

```bash
git fetch --depth 1 origin <commit>
git checkout <commit>
git rev-parse HEAD
```

Der ausgegebene Commit ersetzt die Zeile in `pins.toml`. Forecast und Anomaly teilen sich `Kumo-TS`. Tabular und Relational teilen sich `structured-data-models`. `kumo-engine` ist derselbe Ablauf und bleibt der Trainer.

Neue veröffentlichte Gewichte laden nur nach `published/<urteil>/`, mit `HF_HUB_DISABLE_XET=1`. Die Revision und der SHA in `pins.toml` werden danach gesetzt. `trained/` wird dabei nicht beschrieben. Die Adapter bleiben.

## Anpassen

Dateien unter `mirrors/` werden nicht editiert. Eine Anpassung liegt im Adapter des Urteils: er liest `published/` oder, nach einem Training, die Datei unter `trained/<urteil>/`. Ein Update ersetzt den Spiegel und `published/`. Der Adapter und `trained/` bleiben, deshalb bleibt der Stand updatebar.

Tabular schreibt im mitgelieferten Beispiel eine neue Datei `ckpt-<modell>-<aufgabe>.pt`, nicht über `regressor.pt`. Relational läuft über `kumo-engine` und landet ebenfalls unter `trained/relational/`. Forecast und Anomaly bekommen dort nur dann eine Datei, wenn ihr Paket einen Gewichtslauf hat. Sonst bleibt `published/` die geladene Datei.
