# Aufruf

Ein Fenster, ein Symbol, Empfangsfolge. Die Ordnung ist `orion.asof.order.reorder`. Dieser Ordner sortiert nicht selbst.

## Start

Arbeitsverzeichnis `/workspace/starbit`. Die Schlüssel stehen in `/workspace/starbit/.env`. Sie werden nur gesetzt, wenn sie noch fehlen.

```bash
set -a && source /workspace/starbit/.env && set +a
export PYTHONPATH=/workspace/starbit/polaris/.venv/lib/python3.12/site-packages:/workspace/starbit
python3 -c 'from orion.orchestration.run import main; main()'
```

`main` liest die Konstanten in `run.py`: Fenster `[1796499300138, 1796538462031)`, Symbol `187`, Ströme `depth` dann `deal`, Grenze 5974 ms und 0 ms, Kratzer `/tmp/starbit-stream`.

Die Grenze ist der größte Rückschritt von `recv_ms` in dieser Leseordnung, nur Symbol 187, nur `symbol_id` und `recv_ms`. Gemessen mit `measure()`: Depth 35969036 Zeilen, größter Rückschritt 5974 ms. Deal 187816 Zeilen, Rückschritt 0 ms. Eine Zeile mit genau diesem Abstand bleibt. Alles Ältere bricht ab.

## Was der Lauf tut

Er pinnt das Fenster, liest in Planreihenfolge und gibt Zeilen von Symbol 187 frei, sobald der Scan die Grenze hinter sich hat. Eine Zeile, die älter ist als diese Grenze, bricht den Lauf ab. Sie wird nicht verworfen und nicht nachgezogen.

Der Kratzer liegt auf der Container-Platte. Das Network-Volume bekommt kein Log.

## Was der Lauf nicht tut

Er ruft `first` nicht. Es wird nicht trainiert. Ticker, Fair, Index und Funding haben keine gemessene Grenze und starten nicht. Ein zweiter Start sortiert nichts neu, weil nichts geschrieben wurde.
