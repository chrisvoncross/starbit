# Architektur

Stand 2026-12-24. Gemessen auf dem neuen Baum ist nichts.

## Begründung des Schnitts

Die Farm ist ein unregelmäßiger Strom. Jede Nachricht trägt `recv_ms`. 2026 lesen die starken LOB-Modelle genau solche Ströme als Event-Folge, kausal bis `t`.

Quellen:

- MBOFormer, Oktober 2026: https://arxiv.org/abs/2610.02917
- LOBRE, 18. Dezember 2026: https://arxiv.org/abs/2612.30442
- Order-Flow-Transformer, November 2026: https://arxiv.org/abs/2611.14117

Der freie Aktionsraum 2026 ist der ausführbare Werkzeug- oder Programmzug. Das Modell ruft eine benannte Funktion mit Argumenten. Schema oder Grammatik hält den Zug legal. Constrained Decoding setzt die Maske. Der Leser führt aus. Das Ergebnis kommt zurück.

Grammatik und Griffe sind genau dieser Raum. Eine Lesart ist der Werkzeugruf. `interpret` ist der Leser. I-PTC lässt Programme Werkzeuge rufen und Zustand halten. AlphaEvolve lässt Code schreiben und einen Evaluator werten.

Quellen:

- I-PTC, November 2026: https://arxiv.org/abs/2611.01446
- Constrained Decoding / Tool calling: https://acta.ai/blogs/llm-structured-output-methods-compared
- AlphaEvolve: https://arxiv.org/abs/2506.13131
- RUC-TS, März 2026: https://doi.org/10.5281/zenodo.18899954
- VolSDEFactor, Dezember 2026: https://arxiv.org/abs/2612.03947

Die Aufgabe steht in der Eingabe. Goal-Conditioned Decision Transformer legt das Ziel in den Zustand. Task Tokens geben Task-Tokens in den Transformer.

Quellen:

- Goal-Conditioned Decision Transformer, ICCS 2026: https://www.iccs-meeting.org/archive/iccs2026/papers/167840304.pdf
- Task Tokens, ICLR 2026: https://proceedings.iclr.cc/paper_files/paper/2026/file/987c89953052812d9e4e295418d082b1-Paper-Conference.pdf

Ein agentisches Mesh verbindet viele Agenten über Registry, Transport und Policy. Cosmo braucht einen Sucher, einen Nenner, ein Band, einen Richter.

## Was bleibt

Die Farm bleibt der See. Katalog und Chunks liegen in `orion/ingress/helios`. Die Uhr ist `recv_ms`.

`orion/orchestration` bleibt liegen und wird vom neuen Cosmo nicht gerufen. `run.py`, `along.py` und `see.py` zeigen noch auf den toten Baum.

Die Skalierung bleibt die gemessene Regel aus `altes/alt/scripts/scale/protocol.md`.

Der Richter bleibt die eine Wertung. Die Beweisstunde bleibt draußen.

Grammatik, Griffe und Leser bleiben der Aktionsraum.

## Ordner

Im Root liegen nur `README.md`, `config.py` und `__init__.py`. Der Rest liegt in Unterordnern.

```
orion/models/cosmo/
  README.md
  config.py
  __init__.py
  docs/
    architektur.md
    design.md
  farm/
    __init__.py
    stream.py
    tape.py
    scale.py
  task/
    __init__.py
    mark.py
    turn.py
  read/
    __init__.py
    grammar.py
    interpret.py
  sight/
    __init__.py
    look.py
  net/
    __init__.py
    memory.py
    net.py
  voyager/
    __init__.py
    search.py
    name.py
    run/
    __init__.py
    ckpt.py
    log.py
    train.py
    proof.py
    live.py
  tests/
```

Jedes `__init__.py` markiert nur das Paket und trägt keine Logik.

## Module

Jede Datei hat eine Aufgabe.

| Datei | Macht |
|---|---|
| `config.py` | Alle Zahlen, die Farmquelle und der Lauf. `WAREHOUSE`, `FARM_BUCKET`, Env-Namen, `DEVICE`, `KEEP_LAST`, `SAVE_EVERY`, `KEEP_MS`, `EPOCHS`, `BATCH`, `STREAM_EVERY`, `PATIENCE`, `VAL_MS`, `LR`, `WEIGHT_DECAY`, `CLIP`, `HUBER_DELTA`, `EVENT`, `CONTEXT`, `STATE`, `MEMORY_STEPS`, `AMP`, `AMP_DTYPE`, `TORCH_THREADS`, `TORCH_INTEROP`, `ARROW_CPU`, `ARROW_IO`, `FARM_WORKERS`, `bind()`, `load_env()`, `farm_ready()`. Dazu `LEAD_MS`, `DEPTH`, `TRAIL`, `CANDIDATES`, `SEEK_TURNS`, `POOL`, `LOOKBACK_MS`, `STITCH_MS`, `SEQ_LEN`, `MEASURED_MS`, `BOOKS`, Farmfenster, Champions, `PARAMS`. `BATCH` ist die feste Sichtzahl eines GPU-Schritts für diese GPU, auch für lebende Nennungen. `EVENT` ist 5. `CONTEXT` ist 5. `STATE` ist `WIDTH`. `MEMORY_STEPS` ist 1. `HUBER_DELTA` ist eine Skala. `CANDIDATES` ist 2 und der Boden der Suche. `SEEK_TURNS` ist 3. `POOL` ist 20. |
| `farm/stream.py` | Liest Helios über `WAREHOUSE` aus `config.py`. `farm_ready()` bindet die Pools und lädt die Env. `farm_catalog` hält den Katalog auf der Platte. `LEAF` bildet die Farmtabelle auf den Nachrichtenstrom. Baut `Message`. Ordnet nach `recv_ms`. Hält `STITCH_MS` und `MEASURED_MS`. `walk` ist ein Symbol. `walk_many` mischt die Champions nach `recv_ms`. Ein Farm-Pool liest die Chunks. Der erste Chunk eines Symbols liest der Aufrufer, der nächste liegt voraus. Die ersten Köpfe starten parallel und warten auf diesen Pool. Ein Leser für Training, Beweis und Live. |
| `farm/tape.py` | Eine Quelle: `messages`. Hängt jede Nachricht einmal an. Schreibt die gehörte Zahl über `Hear`, die laufenden Spalten und den gehörten Pfad fort. Anhängen und Rebuild nutzen denselben Druckschritt. Liest die Historie beim Anhängen nicht neu. Hält je Strom den festen Skalen-Zustand `past`. Der Contract-Druck schreibt den Tick. Der Leser schneidet die laufende Spalte. `path_view` hält die Pfad-Arrays bis zum nächsten Pfadschreiben. Buch, Mid und `price_path()` sind der laufende Stand. Kürzt auf `KEEP_MS`. Ein Schnitt ohne Abwurf lässt den Stand stehen. `until(t)` gibt das behaltene Fenster bis `t`. `pack_span` schneidet das Lookback. `hold` und `restore` halten den lebenden Stand für den Checkpoint. |
| `farm/scale.py` | Eine Skalenregel. `Hear` ist der eine laufende Fenster- und Bodenstand. `push` schreibt die gehörte Zahl fort. `fit_last_span` hört denselben Schnitt ohne Neuaufbau der Summen. Die Rohfolge bleibt auf dem Band. |
| `task/mark.py` | `task()` schreibt die eine Aufgabe. `hit()` ist der eine Richter. Tick ist `contract.price_unit`. `near_scale` ist die lebende Skala auf dem Pfad bis `t`. Dieselbe Nähe, dieselbe 200-ms-Grenze. |
| `task/turn.py` | Erkennt die Wende nach Extrem und Halt. Der Halt endet auf dem lebenden `recv_ms`, auch wenn der Mid steht. Schreibt den bestätigten Stand erst nach der Bestätigung. `advance` ist der eine Schritt: anhängen, Pfad, neue Wende, danach `turn`, `origin`, `scale` auf das Band. `heading` liest den offenen Lauf. |
| `read/grammar.py` | Griffe, Satzbau, Tiefe, Legalitätsmaske. `STREAMS` sind die Nachrichtenströme plus `turn`, `origin`, `scale`. `token_id` ist die eine Token-Zahl. Pad ist 0. |
| `read/interpret.py` | Führt eine Lesart auf dem Band bis `t` aus. Eine Zahl oder nichts. `points_at` gibt die Reihe derselben Lesart. |
| `sight/look.py` | Schneidet `messages` auf `LOOKBACK_MS` bis `t`, höchstens `SEQ_LEN`. Polstert die Folge auf `SEQ_LEN`. Liest die schon gehörte Zahl. Baut Task-Ids und behaltene Lesarten über `token_id`. Jede behaltene Zahl hört Preis, Menge oder `arcsinh`. Buch und lebende Skala kommen aus dem Band bis `t`. Strom-Ids, beschränkte Event-Merkmale, dazu der schon gehörte Mid des Pfads und der langsame Kontext des Lookback-Pfads. Dieselbe Sicht am selben Stempel einmal. Upload pinned auf dem Copy-Stream. Die GPU-Tensoren merken den Compute-Stream. |
| `net/memory.py` | Ein getragener Zustand je Symbol. `STATE` und `MEMORY_STEPS` stehen in `config.py`. Liest den alten Zustand, schreibt den neuen nach dem Blick. Hält, lädt und misst den Zustand. |
| `net/net.py` | Kausaler Transformer auf `DEVICE`. Liest die GPU-Sicht und den getragenen Zustand. Wartet auf das Copy-Event. Köpfe: nächster Strom, nächstes Event, Grammatik, Action, Preis. `carry` schreibt den nächsten Zustand. `mixed()` ist der eine Autocast. Nimmt den besten legalen Zug unter der Maske. Größe folgt `PARAMS` in `config.py`. |
| `voyager/search.py` | Ruft mindestens `CANDIDATES` verschiedene lesbare Lesarten, auch wenn das Netz schweigt. Ändert und verbindet die offenen Samen. `DEPTH` bleibt die eine Satztiefe. Maske und Slot-Stand liegen auf der GPU. Der fertige Satz kommt einmal auf die CPU. Lässt `interpret` rechnen. `consider` führt den Satz über die gepaarte Prüfung. Lehrt die Grammatik eine aufgenommene Lesart. Jeder Token-Schritt liest einen eigenen Prefix. |
| `voyager/name.py` | `speak` ist der eine Zug auf dem lebenden `recv_ms`: fragen, nennen oder schweigen. `speak_many` und `price_many` nehmen höchstens `BATCH` Sichten in einem GPU-Schritt. Die Grammatik hält den Stack auf der GPU und liest den fertigen Satz einmal. `settle` wertet Lesarten nach der Bestätigung. `judge` wertet die letzte rechtzeitige Nennung. `carry` behält Stempel ab dem Extrem für den nächsten Lauf. Buch und Skala kommen aus der Sicht. Der Satz nimmt eine Lesart erst nach `SEEK_TURNS`. |
| `run/ckpt.py` | Ein Checkpoint-System. Schreibt `step_N`, setzt `latest`, behält `KEEP_LAST`, lädt den vollen Trainingsstand samt Druckzahl, Band und Walker je Symbol. Netz und Optimizer gehen zuerst auf die CPU. |
| `run/log.py` | Ein Log. Schreibt stdout und `run/keep/events.jsonl`. Eine Wende trägt `chose`, Lesart, behaltene Lesart, `action`, Entry, Stop, Buch, Skala, `nameable`, Seite, Treffer, `rest`. Dazu die kommende Seite und den sichtbaren Weg am Nennstempel: `high`, `model_sell`, Fenster, Drift, Laufrichtung. |
| `run/train.py` | Offline Multi-Epoch. Die Champions laufen parallel auf der Farmuhr. Strom-Schritt alle `STREAM_EVERY` Drucke je Symbol. `speak_many` auf lebenden `recv_ms`, höchstens `BATCH`. Nach der Bestätigung `close_turn`. Nenn-Schritt höchstens `BATCH` volle Sichten aus dem gemischten Strom. Satz je Symbol. Validierung mischt dieselben Champions auf `VAL_MS` ohne Werkzeugschleife. Early Stop `PATIENCE`. `collate` und `mixed()`. Beweisstück draußen. Checkpoint über `ckpt.py`. Resume setzt Band, Walker, offene Nennung und Stempel aus dem Checkpoint. Die Farm liest ab der gespeicherten Farmzeit minus `STITCH_MS` und der gemessenen Rückwärtszeit. Drucke, die schon auf dem Band stehen, bleiben draußen. |
| `run/proof.py` | Feste Beweisstunde. Dieselbe Sicht, derselbe `speak`, derselbe Richter. Schreibt `base` nur bei Abnahme. |
| `run/live.py` | Start erst nach `base`. Dieselbe `speak`-Schleife, Zukunft zu. |
| `tests/` | Eine Prüfung je Modulvertrag. |

Die Aufgabe erreicht das Netz nur über `sight/look.py`. `look.py` liest `task()` und legt die Task-Tokens in jede Sicht. Training, Beweis und Live rufen dieselbe `look()`.

## DRY-Karte

Eine Sache, eine Datei, ein Import.

| Sache | Eine Stelle | Liest |
|---|---|---|
| Zahlen und Farmquelle | `config.py` | jedes Modul |
| Farmtabellen und Rücklauf | `config.py` `MEASURED_MS` | `farm/stream.py` |
| Farmtabelle zu Nachrichtenstrom | `farm/stream.py` `LEAF` | Band, Grammatikprüfung |
| Nachrichtenströme | `read/grammar.py` `STREAMS` | Band, Leser, Sicht |
| Farm zu Nachricht | `farm/stream.py` `walk` | Beweis, Live |
| Gemischter Champion-Strom | `farm/stream.py` `walk_many` | Training, Validierung |
| Rohfolge | `farm/tape.py` `messages` | Sicht, Leser, Richter |
| Preispfad | `farm/tape.py` `price_path()` | Wende, Richter, Lauf |
| Bandschritt | `task/turn.py` `advance` | Training, Beweis, Live |
| Band | `farm/tape.py` | Sicht, Leser, Richter |
| Skala der Reihen | `farm/scale.py` | Sicht |
| Aufgabe | `task/mark.py` `task()` | Sicht, Richter, Lernen, Beweis, Live |
| Richter | `task/mark.py` `hit()` | Suche, Lernen, Beweis, Live |
| Wende | `task/turn.py` | Richter, nach Bestätigung die Sicht |
| Grammatik und Maske | `read/grammar.py` | jeder Zug |
| Token-Zahl | `read/grammar.py` `token_id` | Sicht, Netz, Grammatik |
| Lesart lesen | `read/interpret.py` | Suche, Nennung, Richter, Sicht |
| Gehörte Lesart | `sight/look.py` | Netz |
| Sicht | `sight/look.py` | Sucher und Nenner |
| Netz | `net/net.py` | Sucher, Nenner, Lernen |
| Erinnerung | `net/memory.py` | Netz, Lauf, Checkpoint |
| Voyager | `voyager/search.py` | Lauf |
| Nennung | `voyager/name.py` `speak` | Lernen, Beweis, Live |
| Nennung werten | `voyager/name.py` `judge` | Lernen, Beweis |
| Training | `run/train.py` | Start |
| Checkpoint | `run/ckpt.py` | Training, Beweis, Live |
| Log | `run/log.py` | Training, Validierung, Beweis, Live |
| Beweis | `run/proof.py` | Abnahme |

`farm/stream.py` liest `orion.ingress.helios` mit `WAREHOUSE` aus `config.py`. `farm_ready()` bindet die Pools, lädt `.env` und prüft `R2_ENDPOINT`, `R2_ACCESS_KEY_ID` und `R2_SECRET_ACCESS_KEY`. `LEAF` ist die eine Abbildung. Danach macht der Leser aus Chunk-Zeilen Nachrichten, hält `STITCH_MS` und `MEASURED_MS` aus `config.py`, und gibt den Strom in Empfangszeit weiter. `farm_catalog` hält den Katalog auf der Platte. `walk_many` mischt die Champions nach `recv_ms`. Ein Farm-Pool liest die Chunks. Ein Leser für Training, Beweis und Live.

Datenaufbereitung sind drei Dateien unter `farm/`: `stream.py`, `tape.py`, `scale.py`. Nachricht, Band, Skala.

Eine zweite Schreibweise derselben Aufgabe entsteht nicht. Eine zweite Trefferregel entsteht nicht. Ein zweiter Leser derselben Lesart entsteht nicht.

## Was der alte Baum vermischt hat

`run.read` holt `Message` aus `orion.models.cosmo.interpret` und `walk` aus `orion.models.cosmo.path`. Die Anlieferung war deshalb nur halb außerhalb von Cosmo.

Im alten Cosmo lagen Band, Wende, Grammatik, Leser, Sicht, Jagd, Nennstempel, Lehrer, Pretrain und Live ineinander. Dieselbe Aufgabe stand an mehreren Stellen anders.

## Der neue Schnitt

1. **Anlieferung.** `farm/stream.py` liest Helios und gibt Nachrichten. Training startet auf dem ersten Stück.
2. **Band.** `farm/tape.py` hält das Fenster `KEEP_MS` bis `t`. Nichts nach `t`. Eine Quelle: `messages`. Die gehörte Zahl, `Hear` und `past` liegen daneben. `advance` hängt an und führt den Pfad.
3. **Skala.** `farm/scale.py` macht aus einer Reihe die gehörte Zahl. `Hear.push` schreibt sie fort. `past` trägt die Bodenregel ohne volle Historie.
4. **Sicht.** `messages` schneiden, Tensoren bauen. Task-Tokens, gehörte Folge aller Ströme im Lookback bis `t`, gehörter Mid vom geschriebenen Pfad, gehörte behaltene Lesarten. Nach der Bestätigung der erreichte Stand.
5. **Voyager.** Lesart auf dieser Folge rufen. Leser rechnet. Richter behält oder verwirft.
6. **Nennung.** Entry und Stop, oder Schweigen. Dieselbe Sicht, dieselbe Aufgabe.
7. **Richter.** Eine Funktion.
8. **Lernen.** Strom, Nennen, Werkzeug. Offline Multi-Epoch. Die Champions mischen sich auf der Farmuhr. Batch. GPU-Hot-Path. Dieselbe Aufgabe. Dieselbe Note. Checkpoint hält den vollen Stand. Das Log schreibt jeden Zug.

Netzstart grob 1 Million Parameter. `WIDTH`, `LAYERS` und `HEADS` stehen in `config.py`. Gemessen ist die Trefferzahl noch nicht.

## GPU und Checkpoint

Quellen stehen in [Design](design.md). Der Hot Path ist CUDA mit `bfloat16`. Die Sicht kommt aus `messages`, der gehörten Stromzahl und der gehörten Lesart. Der Checkpoint ist `run/ckpt.py`. `run/keep/` gehört nicht ins Git.

## Was noch fehlt

- Beweis auf der festen Stunde
- Live erst nach bestandenem Beweis
