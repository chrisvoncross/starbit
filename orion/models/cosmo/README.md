# Cosmo

Cosmo setzt Entry und Stop für die nächste Wende. Der alte Baum liegt in `altes/alt`. Dieser Ordner wird neu gebaut.

## Ziel

Ein zentral konfiguriertes, DRY gebautes Modell. Das Band hält nur `KEEP_MS`. Eine Quelle: `messages`. Training lernt den nächsten Druck, nennt Entry und Stop im Batch, sucht Änderungen und Verbindungen der offenen Lesarten und nimmt eine Lesart erst nach der gepaarten Prüfung in den Satz. Offline Multi-Epoch über die Champions auf einer Farmuhr, ohne Vorladen der ganzen Farm. Der Lernschritt liegt auf der GPU. Die Sicht kommt aus `messages` und der gehörten Zahl. Das Netz sieht die Aufgabe und die Entwicklung aller Ströme bis jetzt.

## Aufgabe

Das Netz sieht die Aufgabe und die Folge aller Ströme bis jetzt. `speak` ruft Lesarten auf dem lebenden `recv_ms`, setzt Entry und Stop selbst spätestens 200 ms vor dem Extrem, oder schweigt. Der Halt endet auf derselben Uhr. Der Richter wertet den Treffer.

Eine Wende ist das Extrem plus Halt von mindestens 200 ms in die Gegenrichtung. Am Hoch liegt der Entry nah unter dem Gipfel, der Stop knapp darüber. Am Tief das Spiegelbild. Der Exit ist der Entry der nächsten Gegenwende. Maker-Fill. Stop unberührt.

## Aktionsraum

Grammatik und Griffe bleiben der Aktionsraum. Das ist der ausführbare Werkzeugzug: das Modell ruft eine benannte Lesart mit Argumenten, die Grammatik hält den Zug legal, der Leser führt aus, das Ergebnis kommt zurück.

Zwei Züge, ein Richter:

1. **Voyager.** Mehrere Lesarten rufen. In den Satz, wenn die gepaarte Prüfung über `SEEK_TURNS` hilft.
2. **Nennung.** Entry und Stop nennen, unter derselben sichtbaren Aufgabe.

## Netzgröße

Grober Start: etwa 1 Million Parameter. 10 bis 1000 sind zu klein. 100.000 ist die alte Cosmo-Größe und eher knapp. 10 Millionen ist der nächste Schritt, falls 1 Million bei Zufall bleibt. Gemessen ist das bei uns noch nicht.

## Root

Im Root liegen nur `README.md`, `config.py` und `__init__.py`.

- `docs/` — Architektur und Design
- `farm/` — Strom, Band, Skala
- `task/` — Aufgabe, Richter, Wende
- `read/` — Grammatik und Leser
- `sight/` — Sicht
- `net/` — Netz
- `voyager/` — Suche und Nennung
- `run/` — Checkpoint, Log, Training und Beweis
- `tests/` — Prüfungen

Schnitt, Ordner, Modulliste und DRY-Karte stehen in [Architektur](docs/architektur.md). Begründung und Quellen stehen in [Design](docs/design.md). Die Aufgabe erreicht das Netz über `sight/look.py`.

## Was schon außerhalb liegt

Katalog und Chunks: `orion/ingress/helios`. Das bleibt der Farm-Griff. Die Quelle steht in `config.py`: `WAREHOUSE` auf Bucket `hekios`. Die Zugänge kommen aus der Umgebung: `R2_ENDPOINT`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`.

`orion/orchestration` gehört zum toten Cosmo. Der neue Lauf startet in Cosmo. Training streamt und lernt auf den ersten ankommenden Stücken.

Die Hörskala liegt im Archiv unter `altes/alt/scripts/scale`. Die gemessene Regel bleibt die Übernahme. Die Nähenskala ist `near_scale` auf dem sichtbaren Pfad, Boden `contract.price_unit`.

## Stand

Das Band hält nur `KEEP_MS`. Eine Quelle: `messages`. Anhängen schreibt `Hear` fort: Spalten, Fenstersummen und den gehörten Pfad. Das Netz hört Strom, den gehörten Mid von `price_path()`, den langsamen Lookback-Kontext, behaltene Lesart und den getragenen Zustand. Training mischt die Champions und lernt Strom, Nennen und Werkzeug auf CUDA mit `bfloat16`, siehe Design. Der Preis-Loss ist Huber mit `HUBER_DELTA`. Der Tick liegt auf dem Band. Der Katalog liegt unter `run/keep/catalog.json`. `bind()` hält Torch, Arrow und den einen Farm-Pool. `speak_many` und `price_many` bündeln auf `BATCH`. Die Sicht ist auf `SEQ_LEN` gepolstert. Die Grammatik liest den fertigen Satz einmal. Der Halt wartet nicht auf den nächsten Mid. Nach der Bestätigung bleiben Stempel ab dem Extrem für den nächsten Lauf. `look` vor dem Strom-Schritt und bei der Nennung. Upload läuft auf dem Copy-Stream. Die GPU-Tensoren merken den Compute-Stream. Die Lesart hält Maske und Slots auf der GPU. Der Checkpoint nimmt Netz und Optimizer zuerst auf die CPU und hält Band, Walker und getragenen Zustand. Resume setzt diesen Stand und spielt die Farm nicht von vorn nach. Der alte Lauf liegt unter `run/keep/archive_failed_278`. Der NaN-Lauf liegt unter `run/keep/archive_nan_2168`. Der gemischte Lauf mit vollem GPU-Speicher liegt unter `run/keep/archive_oom_1800`. Der Lauf ohne Band im Checkpoint liegt unter `run/keep/archive_replay_6248`. Der Lauf mit `TICK` `1.0` liegt unter `run/keep/archive_tick_232`. Der Lauf vor dem Startumbau liegt unter `run/keep/archive_scale_998`. Der Lauf vor der Pool-Bindung liegt unter `run/keep/archive_idle_5512`. Der Lauf vor der OpenBLAS-Bindung liegt unter `run/keep/archive_bind_2207`. Der Lauf vor Mid, Huber und der Lesart nur nach eigenem Nennen liegt unter `run/keep/archive_mid_6784`. Der Lauf vor dem langsamen Kontext und der offenen Richtung liegt unter `run/keep/archive_side_5872`. Der Lauf mit Kontext, offener Richtung und festgebissener Suche liegt unter `run/keep/archive_context_5528`. Der Lauf, der beim Nachahmen eines zusammengesetzten Satzes starb, liegt unter `run/keep/archive_teach_1712`. Der Lauf, dessen Suche bei Schweigen des Netzes leer blieb, liegt unter `run/keep/archive_silent_2960`. Der Lauf mit dem CUDA-Speicherfehler liegt unter `run/keep/archive_cuda_1880`. Der blockierende Nachbau liegt unter `run/keep/archive_block_2552`. Der Lauf mit der Glocke 200 ms vor der Wende liegt unter `run/keep/archive_bell_15512`. Der Lauf, der nach der neuen Uhr fast nur Schweigen lernte, liegt unter `run/keep/archive_sit_520`. Der Lauf, der nur die letzte zu späte Nennung wertete, liegt unter `run/keep/archive_late_344`. Der Lauf, dessen Nennstempel am letzten Mid klebte und dessen nächstes Fenster gelöscht wurde, liegt unter `run/keep/archive_clock_1240`. Der Resume-Lauf nach dem ersten GPU-Hot-Path liegt unter `run/keep/archive_hot_31808`. Der Lauf, bei dem Band und Sicht die Historie noch neu lasen, liegt unter `run/keep/archive_scan_2984`. Der Lauf, dessen Suche nach zwei Lesarten stehen blieb, liegt unter `run/keep/archive_pair_6880`. Der kurze Lauf vor dem Aufräumen der Suche liegt unter `run/keep/archive_open_568`. Der Lauf mit dem CUDA-Speicherfehler nach der offenen Suche liegt unter `run/keep/archive_oom_3200`. Der erste Erinnerungslauf vor dem Schreiben mit Gradient liegt unter `run/keep/archive_memory_288`. Beweis und Live sind nicht gestartet. `base.pt` entsteht erst nach bestandenem Beweis. Das Log steht in `run/log.py` und `run/keep/events.jsonl`.
