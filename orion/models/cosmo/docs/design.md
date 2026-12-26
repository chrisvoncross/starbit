# Design

Stand 2026-12-24. Die Recherche unten ist der öffentliche Stand. Unser neuer Baum ist ungemessen.

## Ziel

Das Modell sieht die Aufgabe. Es hört die Entwicklung und die Dynamik aller Datenströme bis `t` vollständig im Lookback. Das Band und der Leser bleiben roh. Es darf aus Grammatik und Griffen eigene Lesarten bauen und diese oder die Rohfolge für Entry und Stop nutzen. Training streamt ohne Vorladen.

## Die Aufgabe

Eine Wende ist das Extrem plus Halt von mindestens `LEAD_MS` in die Gegenrichtung. `LEAD_MS` steht in `config.py` und ist 200. Das Netz sieht die Aufgabe und die Folge aller Ströme bis jetzt. Es setzt Entry und Stop selbst, spätestens 200 ms vor dem Extrem. Früher ist erlaubt. Der Nennmoment ist seine Entscheidung. Der lebende Stempel ist `recv_ms`. Der Halt endet auf dieser Uhr, auch wenn der Mid steht. Gewertet wird die letzte Nennung, die noch rechtzeitig lag. Stempel ab dem geschlossenen Extrem bleiben für den nächsten Lauf. Am Hoch liegt der Entry nah unter dem Gipfel, der Stop knapp darüber. Am Tief das Spiegelbild. Der Exit ist der Entry der nächsten Gegenwende. Der Preis ist das Label. Nähe ist die Regel.

Der Richter kennt die bestätigte Wende. Das Netz sieht sie beim Nennen nicht.

Tick ist `contract.price_unit` dieses Symbols, gelesen vom Band. Die Nähenskala ist `near_scale` auf dem sichtbaren Pfad bis `t`, Boden dieser Tick. Dieselbe Funktion gilt für Sicht, Nennung, `quote` und Richter. `look` liest diese lebende Skala. Das bestätigte `scale`-Blatt bleibt der Stand nach der Wende, nicht die Nenneinheit. Fehlt Tick oder Pfad, gibt es keine Skala und kein Nennen. Die Hörskala in `farm/scale.py` ist eine andere Zahl.

Eine veröffentlichte Arbeit, die genau diese 200-ms-Wende mit Entry und Stop wertet, liegt in der Recherche vom 2026-12-23 nicht vor. Die nächsten Arbeiten sagen Richtung oder Microprice voraus.

## Die Aufgabe in der Eingabe

2026 nennt man dem Transformer die Aufgabe. Feedback bleibt die Note.

1. Eine Schreibweise. Dieselbe wie der Richter: `direction`, Entry-Band, Stop jenseits, beide Seiten. `peak` und `width` bleiben leer. Das kommende Extrem bleibt draußen.
2. Diese Task-Tokens stehen in jeder Sicht, neben der Folge aller Ströme bis `t` und den behaltenen Lesarten. Eine Token-Zahl kommt aus `read/grammar.py` `token_id`. Pad ist 0. Task, Lesart und Grammatik lesen dieselbe Zahl.
3. Der Transformer handelt unter dieser sichtbaren Aufgabe: Lesart rufen, Entry und Stop nennen, oder schweigen. `voyager/name.py` `speak` ist dieser eine Zug für Lernen, Beweis und Live. Er läuft auf dem lebenden Stempel. Die Uhr klingelt nicht 200 ms vor der Wende.
4. Nach der bestätigten Wende darf der erreichte Stand sichtbar werden. Vorher nicht.
5. Lernen, Beweis und Live lesen dieselbe Aufgabe. Der Richter gibt die Note.

Quellen:

- Goal-Conditioned Decision Transformer, ICCS 2026: https://www.iccs-meeting.org/archive/iccs2026/papers/167840304.pdf
- Task Tokens, ICLR 2026: https://proceedings.iclr.cc/paper_files/paper/2026/file/987c89953052812d9e4e295418d082b1-Paper-Conference.pdf
- TG-DT, 2026: https://proceedings.mlr.press/v306/zhang26eh.html

## Der Richter

Ein automatischer Richter ist der gemeinsame Kern der starken Suchschleifen. FunSearch und AlphaEvolve lassen ein Modell vorschlagen und eine feste `evaluate`-Funktion werten.

Unser Richter ist diese Funktion für unsere Aufgabe. Er ist unsere geschriebene Regel. Für diese Aufgabe bleibt Treffer die Zahl. `hit()` ist die eine Funktion. `task()` ist die eine Schreibweise derselben Regel.

Quellen:

- FunSearch, Nature 2023: https://www.nature.com/articles/s41586-023-06924-6
- AlphaEvolve, 2025: https://arxiv.org/abs/2506.13131

## Aktionsraum: Grammatik und Griffe

Wir bleiben bei Grammatik und Griffen. Online geprüft ist das der Werkzeugraum: benannte Lesart, legale Maske, Ausführung, Ergebnis zurück.

Der fortgeschrittene 2026-Pick für einen freien Transformer-Aktionsraum ist der ausführbare Werkzeug- oder Programmzug. Schema oder Grammatik hält den Zug legal. Constrained Decoding setzt die Maske. Genau das tun Griffe und Grammatik hier.

Quellen:

- I-PTC, November 2026: https://arxiv.org/abs/2611.01446
- Constrained Decoding / Tool calling: https://acta.ai/blogs/llm-structured-output-methods-compared
- AlphaEvolve: https://arxiv.org/abs/2506.13131
- Deep Symbolic Regression: https://arxiv.org/abs/1912.04871
- AlphaGen: https://arxiv.org/abs/2306.12964
- VolSDEFactor, Dezember 2026: https://arxiv.org/abs/2612.03947
- AlphaCFG, Januar 2026: https://arxiv.org/abs/2601.22119

## Beobachtung

Das Band hält nur das lebende Fenster. `KEEP_MS` steht in `config.py` und ist `LOOKBACK_MS + STITCH_MS`. Nach jedem Anhängen fällt alles vor `t - KEEP_MS` weg. Die letzte Zeile jedes Stroms und der offene Wende-Ursprung bleiben, auch wenn sie älter sind. Nichts wächst mit der Trainingsdauer.

`until(t)` gibt die behaltenen Drucke bis `t`, nichts danach. Look, Leser und Richter lesen dasselbe Fenster.

Das Band hat eine Quelle: `messages`. Jeder Druck steht dort einmal. Der Contract-Druck schreibt den Tick. Die gehörte Zahl liegt daneben, eine Zahl je Druck, geschrieben beim Anhängen aus `farm/scale.py`. Die Bodenregel der Skala braucht die ganze bisherige Reihe; dafür bleibt je Strom nur der feste Zustand `past` mit `n`, Summe, Quadratsumme und Ursprung. `Hear` in `farm/scale.py` ist der eine laufende Fenster- und Bodenstand. Strom und Pfad schreiben denselben `Hear.push`. Das Anhängen und der Rebuild nach Kürzen oder Resume nutzen denselben Druckschritt. Es liest die Historie nicht neu. Der Leser schneidet die laufende Spalte. Ein Spalten-Cache gilt bis zum nächsten Anhängen und ist keine zweite Rohfolge. Buch, Mid und Preispfad sind der laufende Stand aus denselben Drucken. `price_path()` ist der eine Pfad. `sight/look.py` legt dem Netz die Folge, nicht den letzten Druck. `look` schneidet `LOOKBACK_MS` bis `t`, höchstens `SEQ_LEN`, und liest `messages` plus die gehörte Zahl. Der gehörte Mid kommt vom schon geschriebenen Pfad. Die Pfad-Arrays bleiben bis zum nächsten Pfadschreiben. Die Event-Sicht fittet die Historie nicht neu. Die Event-Merkmale sind Alter, gehörte Zahl, `log1p` der Menge, Seite und der gehörte Mid desselben `price_path()`, den der Walker liest. `EVENT` ist 5. Daneben liegt der langsame Kontext `CONTEXT` 5 aus dem sichtbaren Lookback-Pfad: offene Richtung, Seite der letzten bestätigten Wende, gehörter letzter Turn, gehörter Origin, Mid-Drift. Der Kontext hört diesen Lookback-Pfad aus dem laufenden Pfadstand. Das kommende Extrem bleibt draußen. `direction` liest den offenen Lauf. Jede Zahl, die das Netz sieht, ist gehört. Eine behaltene Preislesart hört dieselbe `hear()` wie der Strom, auf der eigenen Reihe bis `t`. Eine Menge hört `log1p`. Jede andere Zahl, auch Version, Zähler und Zeit, hört `arcsinh`. Der Leser und der Richter bleiben roh. Dazu Buch, Skala, Task-Tokens und behaltene Lesarten. Buch und Skala der Nennung kommen aus dieser Sicht.

Darin liegen Bewegung, Abstand, Abflachen, Verhältnis und Gleichlauf zweier Ströme. Eine Lesart rechnet auf genau dieser Folge.

Das Netz trägt einen Zustand je Symbol. `net/memory.py` hält ihn. Jeder lebende Stempel liest Fenster plus Zustand und schreibt danach den nächsten Zustand. Im Training schreibt der vorige Stempel den Zustand mit Gradient. `STATE` und `MEMORY_STEPS` stehen in `config.py`. Training, Validierung, Beweis und Live tragen denselben Zustand. Der Checkpoint hält ihn je Symbol. Eine neue Epoche startet leer. Das Fenster bleibt.

Quellen:

- Sliding-Window mit festem Zustand, Tensor Cache 2026: https://arxiv.org/abs/2605.22884
- Streaming-Features ohne Neu-Scan, Zipline Mai 2026: https://zipline.ai/blog/approaches-to-streaming-features
- Tiling und Intermediate Representation, Feast: https://docs.feast.dev/master/getting-started/concepts/tiling
- Maglev, festes Gedächtnis 2026: https://arxiv.org/abs/2608.02870
- Zero-Copy Sliding Windows, Juni 2026: https://zaurtarunov.substack.com/p/zero-copy-sliding-windows
- MBOFormer, festes Event-Fenster: https://arxiv.org/abs/2610.02917
- MBOFusion, langsamer Kontext neben dem Event-Fenster, Oktober 2026: https://arxiv.org/abs/2610.02917
- TradeFM, kurzes Token-Fenster schneidet dichten Fluss, November 2026: https://arxiv.org/abs/2611.14117

## Training

Das Farmfenster ist endlich und beschriftet. Das Netz ist kausal. Deshalb lernt es den nächsten Druck, nicht ein maskiertes Zukunftsstück. Drei Lernen, eine Schleife.

1. **Strom.** Alle `STREAM_EVERY` Drucke je Symbol sagt das Netz den nächsten Druck voraus: Strom-Id, Abstand, gehörte Zahl, Menge, Seite, gehörter Mid. Das Label ist der angekommene Druck. Dieselbe Sicht, kausal bis zum vorigen Stempel. `look` baut die Strom-Sicht vor dem Strom-Schritt. Die Nennung liest dieselbe `look` auf dem lebenden Stempel. Die Sicht ist auf `SEQ_LEN` gepolstert. Lebende Nennungen und die Preiswertung laufen in `BATCH` auf einem GPU-Schritt. Die CPU liest Action und Preis erst nach diesem Batch. Der GPU-Schritt läuft, während die CPU den nächsten Druck liest. Die Endlichkeit wird vor dem nächsten GPU-Schritt geprüft.
2. **Nennen.** Ein Nenn-Schritt nimmt höchstens `BATCH` volle Sichten. `BATCH` steht fest in `config.py` für diese GPU, `SEQ_LEN` und das Netz. Eine behaltene Lesart legt eine zweite Sicht in dieselbe Reihe; der Schritt bleibt bei `BATCH`, der Rest geht in den nächsten Schritt. `speak` liest den lebenden `recv_ms`. Nach der Bestätigung lernt jeder Stempel im Fenster nennen. Das Fenster endet `LEAD_MS` vor dem Extrem. Außerhalb lernt jeder `STREAM_EVERY`te Stempel schweigen. Stempel ab dem Extrem bleiben für die nächste Wende. Preis lernt Entry und Stop aus `quote()`. Die Einheit ist die Skala der Sicht am Stempel. Der Preis-Loss ist Huber mit `HUBER_DELTA` 1, also eine Skala. Dieselbe Marke, begrenzter Gradient. Die Seite steckt in der Ordnung Stop gegen Entry. Das kommende Extrem bleibt das Label. `holds()` prüft dieselbe Marke. Ein zweites Ziel entsteht nicht.
3. **Werkzeug.** Training prüft lesbare Lesarten nach der Bestätigung und wenn das Netz fragt. `CANDIDATES` ist der Boden, auch wenn das Netz schweigt. Auf dem lebenden Stempel sucht es nur, wenn das Netz fragt. Die erste ist der Satz des Netzes. Fehlen zwei lesbare Samen, kommen lesbare Blätter dazu. Die weiteren sind Änderungen und Verbindungen dieser Samen. `DEPTH` ist die eine Satztiefe. Reicht das noch nicht für `CANDIDATES`, kommt das nächste lesbare Blatt dazu. Der Leser rechnet. `sit` in der Grammatik ist Schweigen der Lesart. Eine Folge, die der Parser nicht liest, bleibt draußen. `rest()` ist die Note, kleiner ist besser. Gewertet wird der behaltene Satz, nicht eine Lesart allein. Eine neue Lesart bleibt zuerst Versuch. Nach `SEEK_TURNS` gepaarten Wenden kommt sie in den Satz, wenn sie öfter hilft als schadet. Ist der Satz voll, ersetzt sie die schwächste Lesart. Eine behaltene Lesart fällt raus, wenn ihr Fehlen über `SEEK_TURNS` öfter hilft. Die Grammatik ahmt nur eine aufgenommene Lesart nach. Jeder Token-Schritt liest einen eigenen Prefix. Ohne aufgenommene Lesart gibt es keinen Grammatik-Loss. Beweis und Live fragen nur, wenn das Netz fragt.
4. Ein Korpus: alle Champions. Die 26 Bänder laufen parallel, jedes Band ein Symbol. Die Nachrichten mischen sich nach `recv_ms`. Die Nenn-Reihe nimmt volle Sichten aus diesem gemischten Strom. Der behaltene Satz bleibt je Symbol. Training endet `VAL_MS` vor `FARM_END`. Die Validierung ist dieses letzte Stück. Bei `PROOF_SYMBOL` bleibt `[FARM_START, FARM_START+PROOF_MS)` draußen.
5. `EPOCHS` Durchgänge. Early Stop nach `PATIENCE` Epochen ohne kleineren Validierungs-Loss. Treffer und Seite sind die Prüfung, nicht der Loss.
6. Nach der Bestätigung schreibt `advance` `turn`, `origin` und `scale` auf das Band. Vorher bleiben sie draußen.
7. Kein Vorladen der ganzen Farm. Wiederholung ist die Epoche. `SAVE_EVERY` bleibt Checkpoint. Der Katalog liegt auf der Platte. Ein Prozess bindet Torch, Arrow und den Farm-Pool in `config.py` `bind()`. `walk_many` liest die Chunks über diesen einen Pool. Der erste Chunk eines Symbols liest der Aufrufer, der nächste liegt voraus. Die ersten Köpfe starten parallel und warten auf diesen Pool.

`EPOCHS`, `BATCH`, `STREAM_EVERY`, `PATIENCE`, `VAL_MS`, `SEQ_LEN`, `EVENT`, `CONTEXT`, `STATE`, `MEMORY_STEPS`, `CANDIDATES`, `SEEK_TURNS`, `POOL`, `LR`, `WEIGHT_DECAY`, `CLIP`, `HUBER_DELTA`, `AMP` und `AMP_DTYPE` stehen in `config.py`. 10 und 32 sind Startwerte, ungemessen. Die Validierung liest denselben gemischten Champion-Strom auf dem lebenden Stempel und denselben Nenn-Loss ohne Werkzeugschleife und ohne Schritt.

Ein Lauf ohne Strom-Schritt, ohne Epoche, ohne Batch, ohne den gemischten Champion-Korpus und ohne Gradient auf Action und Preis ist kein Training.

## Log

`run/log.py` ist das eine Log. Training, Validierung, Beweis und Live schreiben dieselbe Zeile. Jede Zeile steht auf stdout und in `run/keep/events.jsonl`.

Eine Wende schreibt:

- `chose` — was das Netz zuerst wählt: `sit`, `ask` oder `name`
- `reading` — die Lesart, die der Zug ruft
- `kept_now` — die Lesart, die nach der gepaarten Prüfung in den Satz kommt
- `action` — der Zug nach der Lesart
- `entry`, `stop`, `book`, `scale`
- `nameable`, `side`, `hit`, `rest`
- `high`, `model_sell` — die kommende Seite und die geschriebene Seite, erst nach der Bestätigung
- `window_n`, `window_ms`, `path_n`, `drift`, `heading`, `last_side`, `mid_drift` — der Weg, den die Sicht am Nennstempel sehen konnte
- `memory_norm` — die Länge des getragenen Zustands nach dem lebenden Stempel

Ein Nenn-Schritt schreibt Loss, die Zahl der eigenen Wahlen `sit`/`ask`/`name`, genannte Paare, Seite, Treffer und behaltene Lesarten.

Die Validierung schreibt denselben Wende-Zug ohne Werkzeugschleife, dazu Loss, Seite und Treffer.

Start, Resume, frischer Start, Early Stop, Ende und Beweis schreiben je eine Zeile.

Quellen zum gemischten Korpus:

- LOBERT, 2026: vier Werte, ein Satz Sequenzen, Batch 32. https://arxiv.org/abs/2511.12563
- MarketGPT: 20 Werte im Pretraining. https://arxiv.org/abs/2411.16585
- LOBRE, Dezember 2026: sechs Werte gemeinsam, Samples gemischt. https://arxiv.org/abs/2612.30442
- Encoder-Pretraining, Dezember 2026: gemischter Korpus behält jeden Bereich. https://arxiv.org/abs/2612.31812

Quellen:

- MORE, ICLR 2026: https://proceedings.iclr.cc/paper_files/paper/2026/file/eb3551aeb5390d742733f62d35a98bf6-Paper-Conference.pdf
- LOBERT Next-Message, 2026: https://arxiv.org/abs/2511.12563
- Causal next-event LOB, ICAIF 2026: https://doi.org/10.1145/3858063.3858877
- MBOFormer Early Stop, 2026: https://arxiv.org/abs/2610.02917
- MBOFormer Mid-Änderung im Event, Oktober 2026: https://arxiv.org/abs/2610.02917
- Huber gegen MSE-Bruch, 2026: https://doi.org/10.37648/ijrst.v16i02.005
- Goal-Conditioned Decision Transformer: https://www.iccs-meeting.org/archive/iccs2026/papers/167840304.pdf
- LOBRE Masked Modeling bleibt draußen: das Netz ist kausal. https://arxiv.org/abs/2612.30442

## GPU-Hot-Path

Der Lernschritt liegt auf der GPU. Das Netz steht auf `cuda`. Das Band hängt an, schreibt die gehörte Zahl über `Hear`, die laufenden Spalten und den gehörten Pfad, kürzt auf `KEEP_MS`. `look` liest `messages` und die schon gehörte Zahl. Dieselbe Sicht an demselben Stempel wird einmal gebaut. Tick und lebende Skala kommen vom Bandstand. Upload pinned und `non_blocking` auf dem einen Copy-Stream. Compute wartet auf dessen Event. Die Copy-Stream-Tensoren merken den Compute-Stream, damit der Speicher nicht zu früh neu vergeben wird. Der Checkpoint nimmt Netz und Optimizer auf dem Trainingsfaden auf die CPU, bevor der Hintergrund schreibt. `collate` legt höchstens `BATCH` Sichten auf die GPU. Mixed Precision ist `autocast` mit `AMP_DTYPE` `bfloat16`. Die RTX A5000 liest diesen Typ. Der untrainierte Preis-Loss liegt bei mehreren tausend. `bfloat16` hält die Preisgradienten dieses Schritts endlich. Die Köpfe rechnen den Loss in `float32`. TF32 an. Strom-Schritt, Nenn-Schritt, Nennung und Lesart laufen über `net.mixed()`. Die Grammatik-Maske und der Slot-Stand der Lesart liegen auf der GPU. Der fertige Satz kommt einmal auf die CPU. `speak_many` und `price_many` lesen Action und Preis erst nach dem Batch. Die Sicht liest die lebende Skala. Fehlt sie, bleibt die Skala leer. `bind()` setzt `TORCH_THREADS`, `TORCH_INTEROP`, `ARROW_CPU`, `ARROW_IO`, `FARM_WORKERS` und die OpenBLAS-/OpenMP-Fäden. `FARM_WORKERS` ist die Champion-Zahl. Der Strom-Schritt gibt den Loss zurück, ohne ihn sofort als Zahl zu lesen. Die CPU liest den nächsten Druck, während die GPU rechnet. Die Endlichkeit wird vor dem nächsten GPU-Schritt geprüft.

Im Hot Path steht kein `nvidia-smi`, kein stiller CPU-Fallback, kein Scan der Laufhistorie und kein Python-Rebuild der Event-Liste im Netz. Fehlt CUDA, startet das Training nicht. GPU-Auslastung misst man neben dem Lauf.

Farm-Lesen und Richter bleiben daneben. `farm/stream.py` liest den nächsten Chunk voraus.

Quellen:

- PyTorch Performance Tuning, 2026: https://stevengong.co/notes/PyTorch-Performance-Tuning
- Data Loading, PyTorch 2.16: https://docs.pytorch.org/tutorials/intermediate/intermediate_data_loading_tutorial.html
- pin_memory und non_blocking: https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html
- Copy-Stream und Compute-Overlap, 2026: https://aramdov.substack.com/p/profiling-a-single-gpu-training-bottleneck
- Tensor auf einem anderen Stream merken, PyTorch 2.16: https://docs.pytorch.org/docs/2.16/generated/torch.Tensor.record_stream.html
- Checkpoint zuerst auf die CPU, PyTorch DCP: https://pytorch.org/docs/stable/distributed.checkpoint.html
- PyTorch Thread-Bindung, 2.16: https://docs.pytorch.org/docs/2.16/notes/multiprocessing.html
- Arrow CPU- und IO-Pool: https://arrow.apache.org/docs/python/generated/pyarrow.set_cpu_count.html
- XGrammar: https://proceedings.mlsys.org/paper_files/paper/2025/file/5c20ca4b0b20b0bd2f1d839dc605e70f-Paper-Conference.pdf
- TensorRT-LLM Guided Decoding, 20. Dezember 2026: https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog12_Combining_Guided_Decoding_and_Speculative_Decoding.html
- FACT, 6. Dezember 2026: https://arxiv.org/abs/2612.09790

## Checkpoint

Ein Checkpoint hält den ganzen Trainingsstand: Netz, Optimizer, Schritt, Epoche, bester Validierungs-Loss, Wartezeit, RNG, Farmzeit, Druckzahl je Symbol, behaltenen Satz samt Versuch je Symbol, Band, Walker und getragenen Zustand je Symbol. Resume liest denselben Stand, wenn die Gewichte endlich sind. Mitten in der Epoche muss jedes Band dabei sein. Sonst startet der Lauf frisch. Resume setzt die Bänder aus dem Checkpoint. Die Farm liest ab der gespeicherten Farmzeit minus `STITCH_MS` und der größten gemessenen Rückwärtszeit, damit der Chunk-Überlapp nicht fehlt. Drucke, die schon auf dem Band stehen, bleiben draußen. Die Farm wird nicht von vorn nachgespielt. Resume baut keine GPU-Sicht auf den alten Drucken. Ein Checkpoint ohne das Feld Band ist kein Resume. Nach dem Epochenende hält der Checkpoint Netz und behaltene Lesarten. Die Bänder sind leer, weil die nächste Epoche vorn beginnt. Alte Läufe bleiben unter `run/keep/archive_failed_278`, `run/keep/archive_nan_2168`, `run/keep/archive_oom_1800`, `run/keep/archive_replay_6248`, `run/keep/archive_tick_232`, `run/keep/archive_scale_998`, `run/keep/archive_idle_5512`, `run/keep/archive_bind_2207`, `run/keep/archive_mid_6784`, `run/keep/archive_side_5872`, `run/keep/archive_context_5528`, `run/keep/archive_teach_1712`, `run/keep/archive_silent_2960`, `run/keep/archive_cuda_1880`, `run/keep/archive_block_2552`, `run/keep/archive_bell_15512`, `run/keep/archive_sit_520`, `run/keep/archive_late_344`, `run/keep/archive_clock_1240`, `run/keep/archive_hot_31808`, `run/keep/archive_scan_2984`, `run/keep/archive_pair_6880`, `run/keep/archive_open_568`, `run/keep/archive_oom_3200` und `run/keep/archive_memory_288`. Sie starten diesen Lauf nicht.

Layout:

- `run/keep/step_N/` mit `train.pt` und `.done`
- `latest` zeigt auf den letzten vollständigen Schritt
- die letzten `KEEP_LAST` Schritte bleiben
- Schreiben atomar: erst Temp, dann Umbenennen, dann `latest`
- Speichern läuft neben dem Hot Path
- `run/keep/` bleibt Laufartefakt und liegt in der Gitignore
- `base.pt` entsteht erst nach bestandenem Beweis

Für einen GPU-Lauf reicht `torch.save` dieses Layouts. Distributed Checkpoint ist der 2026-Stand für viele Ränge: parallele Shards, async Save, Resume über `latest`. Unser Lauf hat einen Rang.

Quellen:

- PyTorch Distributed Checkpoint, Stand Oktober 2026: https://docs.pytorch.org/docs/main/distributed/checkpoint.html
- Async DCP, Stand Februar 2026: https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html
- DCP Goodput, September 2025: https://pytorch.org/blog/distributed-checkpoint-efficient-checkpointing-in-large-scale-jobs/
- torchtitan Checkpointer: https://github.com/pytorch/torchtitan/blob/main/torchtitan/components/checkpointer/README.md
- Checkpoint-Intervall und `.done`, Dezember 2026: https://lium.io/blog/checkpoint-long-training-run

## Schleife 1: Voyager

Der Sucher ruft mindestens `CANDIDATES` verschiedene lesbare Lesarten, auch wenn das Netz schweigt. Er ändert und verbindet die offenen Samen. `DEPTH` bleibt die eine Satztiefe. Der Leser rechnet sie auf dem Band bis `t`. `rest()` wertet das geschriebene Preis-Paar des ganzen Satzes. Eine Lesart kommt erst nach `SEEK_TURNS` in den Satz. Schadet sie später, fällt sie raus. Die gewertete Nennung bleibt die lebende Nennung.

Der Startkatalog ist die Griffliste. Neue Griffe entstehen nur mit einem Körper, und nur wenn die Zahl sie behält. `DEPTH` und `TRAIL` stehen in `config.py`.

RUC-TS 2026 sucht symbolische Features und gibt sie an LSTM und Temporal Fusion Transformer. Das ist dieselbe Arbeitsteilung: erst Lesart finden, dann das Netz damit lesen lassen.

- RUC-TS: https://doi.org/10.5281/zenodo.18899954

## Schleife 2: Nennung

Der kausale Transformer liest die Folge aller Ströme bis `t`, die Task-Tokens und die behaltenen Lesarten. Er nennt Entry und Stop, oder er schweigt.

MBOFormer, LOBRE und der Order-Flow-Transformer 2026 lesen Event-Ströme kausal. Unsere Farm liefert Depth, Deal, Ticker und die weiteren Ströme mit `recv_ms`.

Quellen:

- MBOFormer: https://arxiv.org/abs/2610.02917
- Huber gegen MSE, April 2026: https://doi.org/10.37648/ijrst.v16i02.005
- LOBRE: https://arxiv.org/abs/2612.30442
- LOBERT: https://arxiv.org/abs/2511.12563
- Order-Flow-Transformer: https://arxiv.org/abs/2611.14117

TimesFM und Chronos-2 lesen gerasterte Reihen. Unser Band ist unregelmäßig.

- TimesFM: https://github.com/google-research/timesfm
- Chronos-2: https://arxiv.org/abs/2510.15821

## Netzgröße

Grober Start für diese Aufgabe: etwa 1 Million Parameter. Gemessen ist das bei uns noch nicht.

- 10, 100, 1000: zu klein.
- 7.203: MBOFormer 2026, nur kurze Preisrichtung. https://arxiv.org/abs/2610.02917
- 100.000: alte Cosmo-Größe, eher knapp.
- 1,1 Millionen: LOBERT liest LOB-Nachrichten. https://arxiv.org/abs/2511.12563
- 10 Millionen: nächster Schritt, falls 1 Million bei Zufall bleibt.
- 100 Millionen und mehr: Foundation-Größe.
- 10 Milliarden: LLM-Größe, falscher Start für diese geschlossene Aufgabe.

Die Prüfung bleibt: die Seite muss von Zufall weg, die Treffer müssen steigen.

## Config und DRY

`config.py` ist die eine Stelle für Zahlen, Farmquelle und Lauf: `WAREHOUSE`, `FARM_BUCKET`, die Env-Namen, `DEVICE`, `KEEP_LAST`, `SAVE_EVERY`, `LEAD_MS`, `DEPTH`, `TRAIL`, `CANDIDATES`, `SEEK_TURNS`, `POOL`, `STITCH_MS`, `MEASURED_MS`, `BOOKS`, Farmfenster, Champions, Netzstart, `EPOCHS`, `BATCH`, `STREAM_EVERY`, `PATIENCE`, `VAL_MS`, `LR`, `WEIGHT_DECAY`, `CLIP`, `HUBER_DELTA`, `EVENT`, `CONTEXT`, `AMP`, `AMP_DTYPE`, `TORCH_THREADS`, `TORCH_INTEROP`, `ARROW_CPU`, `ARROW_IO`, `FARM_WORKERS`, `bind()`. Die Farmtabellen stehen als Schlüssel von `MEASURED_MS`. `farm/stream.py` `LEAF` ist die eine Abbildung von Farmtabelle auf Nachrichtenstrom. Die Grammatik hält `STREAMS`: dieselben Nachrichtenströme plus `turn`, `origin` und `scale`. Die Werte der Farmzugänge kommen aus der Umgebung.

Training, Beweis und Live hängen denselben Druck über `task/turn.py` `advance` an.

Datenaufbereitung: `farm/stream.py`, `farm/tape.py`, `farm/scale.py`. Mehr Module dafür entstehen nicht.

`orion/orchestration` wird nicht weitergebaut. Der Start liegt in `run/train.py`. Training streamt und lernt auf den ersten Stücken.

Im Root liegen nur `README.md`, `config.py` und `__init__.py`. Jede weitere Logik hat einen Unterordner. Die Karte steht in [Architektur](architektur.md).

## Was wir aus dem Archiv holen

- die gemessenen Farm-Grenzen, jetzt in `config.py`
- Skalierungsregel
- Aufgabenwortlaut und Richterregel, eine Schreibweise
- Grammatik, Griffe und Leser

Nennstempel, doppelte Task-Schreibweisen und Forecast-Köpfe neben der Grammatik bleiben im Archiv, bis eine Messung sie zurückholt.
