# asof

Dieser Ordner schließt ein Fenster des Helios-Stroms, ordnet es und legt es als Log ab. Eine Zeile ist eine Zeile der Börse. Der Name ist der alte Join auf einen Zeitpunkt. Diesen Join gibt es hier nicht mehr. Der Ordner behält den Namen.

Der Ordner liegt neben `ingress/` und `models/`. Gebaut ist nichts. Der Bauplan steht in `ARCHITECTURE.md`.

## Was nur dieser Ordner tut

- Er ruft Helios. Cosmo tut das nicht, auch nicht über eine Ecke. Die Übergabe an Cosmo ist deshalb eine Datei.
- Er schließt das Fenster `[a, b)` auf `recv_ms` über die Ströme. Zehn Tabellen haben zehn Hints. Helios gleicht sie nicht an. Reicht ein dauernd laufender Strom nicht bis `b + slack_ms`, bricht der Lauf ab. `depth` und `deal` ohne Datei im Fenster brechen ebenfalls ab. Ein Loch und eine stille Minute haben dieselbe Reichweite.
- Er sortiert jeden Strom stabil nach `symbol_id` und `recv_ms`. Helios sortiert nicht. `path` kennt `t`, die Ordnung darf `t` nicht kennen.
- Er schreibt die Empfangsfolge einmal: je Strom eine Parquet-Datei und `manifest.json`. Dieselbe Anfrage gibt das Log zurück und sortiert nicht. Aneinander grenzende Fenster liest `read` in dieser Ordnung, ohne neue Sortierung. Der Pin gibt `fit`, `tree` und `exam` dieselben Zeilen nur, solange die geplanten Dateien im Bucket liegen. Der Bucket hält sie nicht. Das Log schon.

## Was das Log ist

- Sieben Ströme für Cosmo: `depth`, `deal`, `ticker`, `fair_price`, `index_price`, `funding`, `contract`. `kline`, `depth_step` und `depth_top` kommen nicht hinein. Der Grund steht in `ARCHITECTURE.md` unter Ströme.
- Das Fenster ist eine Lesegrenze, kein Bin. Leere Millisekunden bleiben leer.
- Die Ordnung ist total: `symbol_id`, `recv_ms`, Rang des Stroms, Stelle im Plan. Der Rang steht im Manifest. Er ist keine Spalte und kein Merkmal.
- `ts` und `cts` bleiben Spalten. Sie ordnen nicht.
- Das Log kennt kein `t`. Es enthält die Zukunft jedes `t`, das Cosmo darin wählt. Die Trennung von Token und Label liegt in Cosmo.

## Was er verweigert

- Keinen Stand zu einem Zeitpunkt, kein Raster, kein Füllen.
- Kein Buch, keinen Touch, keine Skala, kein Label.
- Keine gemeinsame Tabelle der Ströme.
- Keinen Zugriff auf den Bucket außer über Helios. Keinen Import eines Modells. Keinen Live-Pfad.

```
Bucket → helios (pin, scan) → asof (schließen, ordnen, schreiben) → Log je Strom → Cosmo path
```

## Module

Keines ist gebaut.

| Pfad | Tut |
|---|---|
| `source.py` | Einziger Ort, der Helios ruft. Prüft, dass jeder dauernd laufende Strom das Fenster deckt. |
| `order.py` | Sortiert einen Strom stabil nach `symbol_id` und `recv_ms`. |
| `build.py` | Schreibt je Strom eine Parquet-Datei und `manifest.json`. Überschreibt kein Log. |
| `tests/` | Nur gebaute Daten. `test_fence.py` verbietet Bucket, PyIceberg, `nebula`, Modelle, Buch und Label. |

Kein `book.py`, kein `last.py`, kein `label.py`.

## Was offen ist

Dass die Sortierung teuer ist, ist nicht belegt. Zeit und Speicher sind nicht gemessen. Der Rücklauf von `recv_ms` über eine Siegelgrenze ist nicht gemessen, `slack_ms` ist eine Setzung. Schema und Takt von `contract` sind nicht geprüft. Die Liste steht in `ARCHITECTURE.md` unter Offen.
