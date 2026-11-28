# helios

Dieser Ordner ist ein Leser. Er stellt die Zeilen der Börse aus dem Bucket `helios` bereit. Er verarbeitet sie nicht. Das Band sind öffentliche Websocket-Daten der MEXC-Futures, als Iceberg-Tabellen unter `warehouse/`. Der Weg ist ein Plan und ein Scan. Ein Streaming-System ist das nicht.

Gebaut ist nichts. Der Bauplan steht in `ARCHITECTURE.md`.

## Was der Ordner tut

- Er liest je Tabelle den Hint selbst und schneidet den Zeilenumbruch ab. PyIceberg bekommt den vollen Pfad der `metadata.json`. Die Tabellenwurzel scheitert hier.
- Er plant über `recv_ms`, nie über `event_day` allein. Bei `kline` ist `event_day` der Kerzenanfang.
- Er schreibt die Dateiliste nach `plan.json`. Diese Liste ist der Pin. Die `snapshot_id` steht im Plan und lebt nur ein bis zwei Siegel.
- Er liest die geplanten Parquet-Dateien mit PyArrow, Row Group für Row Group, nur die geforderten Spalten.
- Er gibt die Zeilen der Börse aus, Werte unverändert, in der Reihenfolge des Plans. Das ist der Strom. Ein Raster und eine Sortierung entstehen hier nicht.

## Was er nicht tut

- Kein Buch, kein Label, keine Entscheidungszeile, keine Summen. Kein erfundener Zeitpunkt, kein `stride`, kein Horizont, kein Raster.
- Keine Order-Hürde. Sie steht in Kumoverse unter `docs/DESIGN.md`, Abschnitt Zeit, und ist keine Messung.
- Der einzige Aufrufer ist `orion/asof`. Ein Modell öffnet den Bucket nicht und ruft Helios nicht. Helios importiert weder `orion.asof` noch `orion.models`.
- Er urteilt nicht, ob ein Fenster über mehrere Tabellen gedeckt ist. Er nennt je Tabelle die Reichweite von `recv_ms`. Das Urteil fällt in `asof`.
- Er legt keine Datendatei lokal ab und heilt nichts am Farmer. Die Liste steht in `ARCHITECTURE.md` unter „Was beim Farmer liegt“.
- Er importiert `orion.ingress.nebula` nicht.
- Er schreibt nicht in den Bucket. Er liest `raw/` nicht und listet `data/` nicht.
- Er nutzt `to_arrow()`, `to_arrow_batch_reader()` und Pandas nicht. Der Leser von PyIceberg hält ganze Dateien.

## Module

Keines ist gebaut.

| Pfad | Tut |
|---|---|
| `pin.py` | Hint, Prüfung, Plan, `plan.json`. Einziger Ort mit PyIceberg. |
| `scan.py` | Liest die geplanten Dateien mit PyArrow, Row Group für Row Group. Kennt Iceberg nicht. Ändert keine Werte. |
| `tests/` | `test_pin.py`, `test_scan.py`, `test_fence.py`. Öffnet den Bucket nicht. `test_fence.py` verbietet `nebula`, `orion.asof`, Modelle, Buch und Label. |

Kein `book.py`, kein `label.py`, kein `rows.py`, kein `lake.py`.

## Was offen ist

Der Bucket ist ein Spiegel ohne zugesagte Reihenfolge. Zehn Tabellen haben zehn Hints und keinen gemeinsamen Commit. Das Extra `cosmo` in `pyproject.toml` nennt `pyarrow>=26,<27`, geprüft ist 26.0.1. Die älteren Extras nennen weiter `pyarrow>=18,<20`. Die Liste steht in `ARCHITECTURE.md` unter Offen.
