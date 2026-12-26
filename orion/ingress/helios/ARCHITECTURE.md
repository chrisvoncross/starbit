# helios — Bauart

Helios liest die Live-Farm `hekios` auf Tigris. Die Farm siegelt Chunks. Jeder Snapshot unter `warehouse/snapshots/` nennt die Dateien dieses Chunks und `through_recv_ms`.

Der Leser geht den Katalog in Siegelfolge. Neue Siegel werden beim nächsten Lesen gesehen. Er öffnet nur die genannten Dateien. `data/` wird nicht gelistet. Eine lokale Farm-Kopie entsteht nicht.

Ein Modell darf den Katalog und die Chunks lesen. Die Monate bleiben im Bucket. Lokal liegt der aktuelle Chunk und der kurze Überlappungs-Halt.

## Module

| Pfad | Tut | Tut nicht |
|---|---|---|
| `catalog.py` | Snapshots listen und lesen. Chunks nach `through_recv_ms`. | Liest keine Datenzeile. Listet `data/` nicht. |
| `chunk.py` | Öffnet die genannten Dateien. Überspringt fremde Row Groups und filtert ein Symbol. | Sortiert nicht. Schreibt nicht. Öffnet keine ungenannte Datei. Die Farm behält ihre Row Groups. |
