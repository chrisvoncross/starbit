# helios

Dieser Ordner liest die Farm. Der Katalog `warehouse/snapshots/` nennt die Chunks in Siegelfolge. Jeder Snapshot nennt die Dateien dieses Chunks. Helios öffnet nur diese Dateien.

## Was der Ordner tut

- Er liest den Katalog, sieht neue Siegel und ordnet die Chunks nach `through_recv_ms`.
- Er öffnet die genannten Parquet-Dateien in Batches und behält ein Symbol.
- Er gibt die Zeilen der Börse aus. Werte bleiben unverändert.

## Was er nicht tut

- Er listet `data/` nicht und keine Tabellenordner.
- Er plant kein Fenster über alle Dateien.
- Er schreibt keine lokale Kopie der Farm.
- Er importiert weder `orion.asof` noch `orion.models`.

## Module

| Pfad | Tut |
|---|---|
| `catalog.py` | Snapshots lesen, Chunks in Siegelfolge. |
| `chunk.py` | Die genannten Dateien eines Chunks lesen. |
| `tests/` | Nur gebaute Daten. Öffnet den Bucket nicht. |
