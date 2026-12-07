# helios — Bauart

Helios ist ein Leser. Er stellt die Zeilen der Börse aus dem Bucket bereit. Er verarbeitet sie nicht. Der Weg ist ein Iceberg-Plan und ein Parquet-Scan. Ein Streaming-System ist das nicht. Helios importiert `orion.ingress.nebula` nicht.

Gebaut ist nichts. Dieser Text ist der Bauplan. Wo eine Aussage trägt, steht die Quelle im Satz. Die Adressen stehen am Ende.

## Quelle

Der Bucket heißt `helios` und liegt auf Tigris, Endpunkt `https://t3.storage.dev`. Darin liegen öffentliche Websocket-Daten der MEXC-Futures. Der alte 15-Sekunden-Kerzen-See ist das nicht.

| Präfix | Inhalt | Gelesen |
|---|---|---|
| `fleet/` | Zustand der Farmer | nein |
| `raw/*.zst` | die Aufzeichnung | nein |
| `registry/` | `symbol-id-map.json`, `contract-log.jsonl` | nein |
| `warehouse/<tabelle>/` | zehn Iceberg-Tabellen | ja |

Die Tabellen sind `contract`, `deal`, `depth`, `depth_step`, `depth_top`, `fair_price`, `funding`, `index_price`, `kline`, `ticker`. Jede hat `metadata/version-hint.text`, eine `metadata.json`, Manifeste und `data/event_day=YYYY-MM-DD/*.parquet`.

Körnung, gemessen am 2026-11-26. Dauernd laufen deal, depth, depth.full, depth.step, kline, ticker, fair.price, index.price und funding.rate. `depth` trägt jede Version, oft mit einer Ebene. `depth_top` ist depth.full mit 20 Ebenen je Seite. `contract` ist dünn. Einen REST-Schnappschuss zum Start gibt es nicht. Tiefe Ebenen, die noch keine Version berührt hat, fehlen am Anfang. Das ist hingenommen.

Aufbau, gemessen am selben Tag gegen 16:20 UTC an den Metadaten von `depth`, `deal` und `kline`:

- Format-Version 2. Partition `identity(event_day)`. Ein Schema je Tabelle. Nur Anhängen. Keine Delete-Datei.
- Ein Siegel schreibt je Tabelle und Partition eine Datei, etwa alle 30 bis 40 Minuten. Eine Depth-Datei hat rund 67 Mio. Zeilen und 540 MB.
- Die Manifeste tragen Unter- und Obergrenze jeder Spalte, auch von `recv_ms`.
- In der `metadata.json` stehen zwei Snapshots. Bei `deal` und `kline` stammen beide aus demselben Siegel. Ein Snapshot lebt also ein bis zwei Siegel, eine halbe bis gut eine Stunde.

Stichprobe am selben Tag, je eine Datei von `depth`, `depth_top` und `deal`:

- Eine Depth-Datei hat vier Row Groups zu rund 17 Mio. Zeilen und einen kleinen Rest. Die Row Groups folgen der Zeit, je etwa acht Minuten, und überlappen um etwa zwei Sekunden.
- In der Datei liegen Blöcke zu 65 536 Zeilen. Jeder Block ist nach `symbol_id` sortiert. Die Datei als Ganzes ist nicht sortiert. Kein Manifest-Eintrag nennt eine Sortierung.
- `recv_ms` läuft in Dateireihenfolge je Symbol zurück, bei `depth` bis 188 ms, bei `deal` bis 30 s.
- Preise sind `decimal(38,12)`.

`kline` teilt nach dem Anfang des Kerzenfensters, nicht nach dem Empfang. Die Monatskerze liegt unter `event_day=2026-11-01`, die Wochenkerze unter dem Montag `2026-11-23`. Beide tragen die `recv_ms` vom 26. Ein Filter auf `event_day = 2026-11-26` ließ 5 von 15 Dateien übrig und verlor Monat und Woche.

## Was die Tabelle zusagt

Innerhalb einer Tabelle hält die Zusage. Wer eine `metadata.json` geladen hat, sieht genau deren Snapshot, und Dateien ändern sich nach dem Schreiben nicht (Iceberg-Spec, Optimistic Concurrency und File System Operations).

Darüber hinaus hält sie nicht.

- Die Spec kennt `version-hint.text` nicht. Die Datei ist eine Gewohnheit der Hadoop-Tabellen. Den Commit über das Dateisystem nennt die Spec veraltet und auf Object Stores unsicher, er entfällt mit Version 4 (Iceberg-Spec, File System Tables). Der Grund ist der Commit, nicht das Listing.
- Der Schreiber baut die Tabelle lokal. `location`, das Metadaten-Log und die Liste des älteren Snapshots tragen noch `file:///tmp/helios-live/...`. Bei `deal` sind die Manifest-Liste, die Manifeste und die Parquet-Pfade des aktuellen Snapshots schon `s3://helios/warehouse/`. Wer nur den aktuellen Snapshot plant, öffnet die Daten. Wer `location` oder den älteren Snapshot braucht, nicht. Bei zwei beobachteten Siegeln kamen Daten, Manifest, Manifest-Liste, `metadata.json` und zuletzt der Hint. Zugesagt ist diese Reihenfolge nirgends.
- Zehn Tabellen haben zehn Hints. Einen gemeinsamen Commit gibt es nicht. Die Hints eines Siegels kamen über etwa eine Minute verteilt.
- Der Bucket ist vom Typ `global`, die Daten liegen in `fra`. Lesen aus derselben Region ist stark konsistent, aus einer anderen nur schließlich (Tigris, Consistency).
- Am 25. lagen Dateien unter `event_day=2026-11-25`. Am 26. waren sie weg. Der See wurde mindestens einmal geleert.

Ein `ListObjects` über `data/` ist kein Plan. Eine Datendatei lag sechs Sekunden vor ihrem Hint im Bucket. Ein Listing hätte sie gezeigt, bevor ein Snapshot sie nannte.

## Lese-Pfad

Geprüft mit PyIceberg 0.12.0 und PyArrow 26.0.1. Das Extra `cosmo` in `pyproject.toml` nennt `pyarrow>=26,<27` und `pyiceberg==0.12.0`. Die älteren Extras nennen weiter `pyarrow>=18,<20`. Mit PyArrow 18 oder 19 ist nichts geprüft.

Der Aufrufer nennt Tabellen, Spalten und ein Fenster `[a, b)` auf `recv_ms`.

**1. Zugang.** Endpunkt und Schlüssel kommen aus der Umgebung. Sie stehen in keinem Log und nicht im Plan. PyIceberg bekommt sie als `s3.endpoint`, `s3.region`, `s3.access-key-id` und `s3.secret-access-key` (PyIceberg, Configuration).

**2. Hint.** `pin.py` liest `version-hint.text` selbst und schneidet den Zeilenumbruch ab. Darin steht der Name der `metadata.json`. Endet der Inhalt nicht auf `.metadata.json`, bricht der Lauf ab. `StaticTable.from_metadata` bekommt den vollen Pfad der `metadata.json`. Die Tabellenwurzel scheitert hier. Den Auflöser gibt es seit 0.10.0. Er schneidet den Umbruch nicht ab und sucht `…metadata.json.metadata.json` (gemessen mit 0.12.0; Quelltext `StaticTable._metadata_location_from_version_hint`). Fehlt die genannte Datei, wird der Hint neu gelesen. Der Schreiber räumt alte `metadata.json` weg.

```python
name = get(f"warehouse/{t}/metadata/version-hint.text").decode().strip()
table = StaticTable.from_metadata(f"s3://helios/warehouse/{t}/metadata/{name}", properties)
snap = table.current_snapshot()
```

**3. Prüfung.** Format-Version 2. Genau ein Schema. Partition `identity(event_day)`. Der Snapshot nennt null Delete-Dateien, und keine Aufgabe im Plan trägt eine. Trifft eines nicht zu, bricht der Lauf ab. Der Scan liest Parquet ohne PyIceberg. Deletes und ein geändertes Schema würde er nicht sehen. Equality-Deletes liest auch PyIceberg 0.12.0 nicht, es wirft einen Fehler (Quelltext `plan_files`).

**4. Plan.** Der Filter ist `recv_ms`, nie `event_day` allein. Bei `kline` ist `event_day` der Kerzenanfang.

```python
tasks = table.scan(row_filter=f"recv_ms >= {a} and recv_ms < {b}",
                   snapshot_id=snap.snapshot_id).plan_files()
```

Der Plan wirft Dateien über die Grenzen in den Manifesten weg, bevor eine geöffnet wird (Iceberg-Spec, Scan Planning; Quelltext `_open_manifest`). Gemessen an einem Fenster von einer Minute: `depth` 1 von 5 Dateien, `kline` 3 von 15.

Eine `snapshot_id`, die nicht mehr in der `metadata.json` steht, gibt bei `plan_files()` eine leere Liste und keinen Fehler (gemessen). `pin.py` plant deshalb nur den Snapshot, den es aus derselben `metadata.json` gelesen hat. Ein leerer Plan ist dann ein Ergebnis: keine Datei schneidet das Fenster. Bei einem dünnen Strom wie `contract` kommt das vor. `plan.json` nennt null Dateien und die Reichweite. Ob das Fenster damit gedeckt ist, urteilt der Aufrufer.

**5. Pin.** Jede geplante Datei bekommt ein `HEAD`. Die Größe muss der im Manifest gleichen. Dann schreibt `pin.py` `plan.json`: je Tabelle Ort der `metadata.json`, `snapshot_id`, Folgenummer, Zeit des Siegels, das Schema mit Feld-IDs, die Reichweite, und je Datei Pfad, Größe, Zeilenzahl und die Grenzen von `recv_ms`. Die Dateien stehen in der Reihenfolge ihrer Untergrenze von `recv_ms`, bei gleicher Untergrenze nach Pfad. Dazu das Fenster und ein Hash über alles. Ab hier liest der Lauf keine Iceberg-Metadaten mehr.

Der Pin ist die Dateiliste, nicht die `snapshot_id`. Die Zahl steht im Plan, lebt aber nur ein bis zwei Siegel. Bewegt sich der Hint im Lauf, ändert das nichts: neue Siegel hängen Dateien an, die geplanten bleiben. Verschwindet eine geplante Datei, bricht der Lauf ab. Er überspringt sie nicht.

Der Leser gleicht die Tabellen nicht an. Jede hat ihren eigenen Snapshot. Die Reichweite einer Tabelle ist die kleinste Untergrenze und die größte Obergrenze von `recv_ms` über alle Dateien ihres Snapshots, nicht nur der geplanten. Helios nennt sie. Es urteilt nicht darüber.

**6. Scan.** `scan.py` öffnet die geplanten Dateien mit PyArrow, in der Reihenfolge des Plans. Es prüft die Feld-IDs der Datei gegen das Schema im Plan. Jede Row Group einer geplanten Datei wird gelesen. Die Fußzeile wirft keine weg. Liegt ein `recv_ms` außerhalb der Grenze, die die Datei selbst nennt, bricht der Lauf ab und schreibt die Datei in den Log. Keine Zeile wird deshalb verworfen. Gelesen wird Row Group für Row Group, nur die geforderten Spalten. Zeilen außerhalb des Fensters gibt der Filter auf `recv_ms` nicht aus. Sie bleiben auf R2 und fallen in das Fenster, das ihren Stempel hält.

```python
pf = pyarrow.parquet.ParquetFile(fs.open_input_file(path))
for batch in pf.iter_batches(row_groups=kept, columns=cols):
    ...
```

`to_arrow()`, `to_arrow_batch_reader()` und Pandas bleiben zu. Der Batch-Leser von PyIceberg legt je Datei alle Batches in eine Liste und reicht alle Dateien zugleich an einen Thread-Pool (Quelltext `ArrowScan.to_record_batches`, 0.10.0 bis 0.12.0). Issue 2407 dazu ist offen, der Fix 4028 wurde ungemergt geschlossen. Der Leser hielte ganze Depth-Dateien, nicht einen Batch.

**7. Ausgabe.** Die Ausgabe sind Arrow-Batches mit den Zeilen der Börse. Die Werte sind unverändert. Ein Preis bleibt `decimal(38,12)`. Die Reihenfolge ist die des Plans: Datei für Datei, Row Group für Row Group, Zeile für Zeile wie in der Datei. Der Leser sortiert nicht. Nach `recv_ms` ist der Strom also nicht geordnet.

Die Ausgabe ist der Strom, Datei für Datei, ungeordnet. Ein Raster, ein Stand zu einem Zeitpunkt und eine Sortierung entstehen hier nicht. Der einzige Aufrufer ist `orion/asof`. Er schließt das Fenster über die Ströme, ordnet es und legt es ab. Ein Modell öffnet den Bucket nicht und ruft Helios nicht. Helios importiert weder `orion.asof` noch `orion.models`.

Wiederholbar ist ein Lauf, solange die geplanten Dateien im Bucket liegen. Danach nicht. Helios legt keine Datendatei lokal ab. Die einzige lokale Kopie ist das Log von `asof`.

## Module

| Pfad | Tut | Tut nicht | Ein → Aus |
|---|---|---|---|
| `pin.py` | Schritte 1 bis 5. Hint, Prüfung, Plan, `plan.json`. Einziger Ort mit PyIceberg. | Liest keine Datenzeile. Schreibt nicht in den Bucket. Listet `data/` nicht. Löst den Hint nach dem Plan nicht neu auf. Hält keine Zugangsdaten fest. | Tabellen, Fenster `[a, b)` → `plan.json` |
| `scan.py` | Schritte 6 und 7. Liest die geplanten Dateien mit PyArrow, Row Group für Row Group. | Kennt Iceberg nicht. Ändert keine Werte. Sortiert nicht. Öffnet keine Datei außerhalb des Plans. Überspringt keine fehlende. Kein `to_arrow()`, kein Pandas. | `plan.json`, Tabelle, Spalten → Arrow-Batches |
| `tests/` | `test_pin.py`, `test_scan.py`, `test_fence.py`. Nur gebaute Daten. `test_fence.py` verbietet `nebula`, `orion.asof`, Modelle, Buch und Label in diesem Ordner. | Öffnet den Bucket nicht. | |

Es sind zwei Module, weil der Plan Iceberg braucht und das Lesen nicht. Der Leser von PyIceberg hält ganze Dateien. Ein Snapshot lebt höchstens zwei Siegel. Der Pin muss also eine Datei auf der Platte sein, aus der der Scan ohne Metadaten neu läuft.

Weitere Module gibt es nicht. Kein `book.py`, kein `label.py`, kein `rows.py`, kein `lake.py`. Einen Shell-Start gibt es nicht.

## Was beim Farmer liegt

Sieben Punkte. Die Belege stehen oben. Helios heilt keinen davon, `asof` auch nicht. Helios liest darum herum oder bricht ab. Es schreibt nichts zurück.

| Punkt | Was Helios tut |
|---|---|
| Der Commit läuft über das Dateisystem und den Hint, nicht über einen Katalog. | Liest den Hint. Eine andere Stelle, die den Stand nennt, gibt es nicht. |
| `version-hint.text` endet auf einen Zeilenumbruch. | `pin.py` schneidet ihn ab. |
| `location`, das Metadaten-Log und die Liste des älteren Snapshots tragen `file:///tmp/helios-live/`. | Plant nur den aktuellen Snapshot. Dessen Pfade sind `s3://`. `location` und den älteren Snapshot braucht der Lese-Pfad nicht. |
| Ein Snapshot lebt ein bis zwei Siegel. | Der Pin ist die Dateiliste in `plan.json`, nicht die `snapshot_id`. |
| Es gibt keinen Commit über mehrere Tabellen. | Gleicht nicht an. Nennt je Tabelle die Reichweite. Das Urteil fällt in `asof`. |
| Der See wurde mindestens einmal geleert. | Fehlt eine geplante Datei, bricht der Lauf ab. Ein alter Plan ist dann nicht mehr lesbar. |
| Einen REST-Schnappschuss des Buchs gibt es nicht. Das ist Absicht. | Verlangt ihn nicht. Hier entsteht kein Buch. |

## Offen

Nichts davon ist gemessen oder entschieden.

- Ob der Spiegel die Reihenfolge bis zum Hint immer hält. Belegt sind zwei Siegel.
- Von wo gelesen wird. Außerhalb von `fra` kann der Hint alt sein.
- Ob die Manifest-Grenzen von `recv_ms` jede Zeile ihrer Datei decken. Der Plan verlässt sich darauf. Belegt ist der Rücklauf in der Datei, nicht ein Fall mit falscher Grenze.
- Wie viel Speicher eine Row Group von `depth` im Scan braucht. Gerechnet ist etwa 1 GB bei 17 Mio. Zeilen. Gemessen ist das nicht.
- Ob der Lese-Pfad mit PyArrow 18 oder 19 läuft.
- Je Datendatei steht ein Manifest. Der Schreiber hat sie bisher nicht zusammengefasst. Der Plan kostet je Tabelle einen Abruf je Manifest.
- Die Stichprobe ist ein Nachmittag und eine Datei je Tabelle.

## Nicht

Kein Buch. Kein Label. Keine Entscheidungszeile. Keine Summen. Kein erfundener Zeitpunkt, kein `stride`, kein Horizont, kein Raster, kein Angleichen der Tabellen. Keine Order-Hürde: sie steht in Kumoverse unter `docs/DESIGN.md`, Abschnitt Zeit, und ist keine Messung.

Kein Import von `orion.ingress.nebula`. Kein gemeinsamer Typ mit dem Stundenstrom, kein Vorgriff, kein Ring, kein Training. Kein Schreiben in den Bucket. `raw/` wird nicht gelesen. `data/` wird nicht gelistet. Kein Katalog. Kein Verdichten, kein Verfallen von Snapshots. Kein Live-Pfad. Kein DuckDB und kein Polars, gegen diese Tabelle ist keines geprüft.

## Quellen

- Iceberg-Spec: https://iceberg.apache.org/spec/
- PyIceberg, Static table und Scan: https://py.iceberg.apache.org/api/
- PyIceberg, Configuration: https://py.iceberg.apache.org/configuration/
- PyIceberg, Quelltext 0.12.0: https://github.com/apache/iceberg-python/tree/pyiceberg-0.12.0/pyiceberg
- PyIceberg, Issue 2407 und PR 4028: https://github.com/apache/iceberg-python/issues/2407, https://github.com/apache/iceberg-python/pull/4028
- PyArrow, `ParquetFile.iter_batches`: https://arrow.apache.org/docs/python/generated/pyarrow.parquet.ParquetFile.html
- Tigris, Consistency: https://www.tigrisdata.com/docs/concepts/consistency/
