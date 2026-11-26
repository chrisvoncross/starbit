# Lauf vom 2026-11-19

Veröffentlichte Gewichte. Nichts trainiert. Kein Checkpoint.

## Aufbau

`run/rows.py`. Zehn Stunden, 2026-11-19T02 bis T11. Vier Schlüsse je Stunde, 02:07:15 bis 11:52:15. Dieselben 32 Symbole, die ersten 32 Ids, die am ersten Schluss 512 Kerzen haben: 2 4 7 10 11 12 13 14 15 17 18 22 23 26 27 29 31 32 33 34 37 38 39 40 41 43 44 45 50 51 52 53. 1 280 Zeilen. Eine Zeile ist ein Schluss und ein Symbol mit dem Abstand der nächsten Kerze in Ticks.

Tabular, Forecast und Anomaly lesen alle Zeilen in einem Durchgang. Relational fittet je Schluss, `FAST` 1 000, 31 Exemplare je Symbol. Tabular und Relational geben q250, q500, q750. Anomaly läuft gestapelt, 4,3 s je Zeile.

Die Basis ist der Median der 256 vorigen Abstände desselben Symbols. Gemessen wird Pinball bei 0,5 auf q500.

Die Ausgaben liegen unter `/var/kumoverse-run/rows/`: `panel.npz`, `tabular.npz`, `relational.npz`, `forecast.npz`, `anomaly.npz`, `audit.json`, `run.log`. `/var` ist das Overlay des Containers.

## Ergebnis

| Modell | Hoch | Tief | Basis Hoch | Basis Tief | Unter der Basis |
| --- | --- | --- | --- | --- | --- |
| Tabular | 1,453 | 1,256 | 1,947 | 1,945 | 31 von 32 Symbolen, 37 von 40 Schlüssen |
| Relational | 2,005 | 1,976 | 1,947 | 1,945 | 12 von 32 Symbolen, 17 von 40 Schlüssen |

Tabular liegt unter der Basis. Das 95-%-Intervall über die Schlüsse für die Differenz je Zeile ist −1,51 bis −0,90 Ticks. Ohne Symbol 41 sind es 0,96 und 0,92 gegen 1,41 und 1,42.

Relational liegt über der Basis. Seine Ausreißer über 20 Ticks stammen fast alle von Symbol 41. Symbol 41 springt bis 160 Ticks.

Forecast trifft die Richtung der nächsten Kerze in 50,3 % von 1 144 Zeilen mit Bewegung. Spearman des Schritts gegen die Bewegung 0,002. Der Median des Schritts ist 0,00 Ticks, das 99. Perzentil des Betrags 148 Ticks.

Anomaly. Spearman des Fehlers gegen die Spanne der nächsten Kerze −0,004, innerhalb eines Symbols 0,015. Die mittlere Spanne der letzten 20 Kerzen erreicht 0,15.

Mit veröffentlichten Gewichten trägt nur Tabular. Ein Stacker hätte nichts zu kombinieren.

## Leckprüfung

83 % der Zeilen haben auf einer Seite einen negativen Abstand. Die nächste Kerze handelt oft ganz auf der anderen Seite des Schlusses. Das ist der Sprung zwischen Geld und Brief.

Die stärksten Merkmale gegen Hoch minus Tief sind `sell_vwap_deviation` (Spearman −0,45), `long_short_open_ratio` (−0,42), `buy_vwap_deviation` (−0,41) und `ofi_normalized` (+0,31). Nach `altes/lyra/scripts/feature_factory/lib/gold_kernels.py` ist `sell_vwap_deviation` `(sell_vwap − mid) / mid`. `sell_vwap` kommt aus den Taker-Verkäufen derselben Kerze, `mid` aus `depth_best_bid` und `depth_best_ask` derselben Kerze. Das ist Information am Schluss.

Ein Leck würde eine Korrelation nahe 1 und einen Pinball nahe 0 zeigen. Gemessen sind 0,45 und 0,96 gegen 1,41. Ein Leck ist nicht gefunden.

Offen ist der Erzeuger im Lake. Sein Code liegt nicht in diesem Repo. Ob er das Orderbuch am Ende der Kerze nimmt und nicht danach, ist nicht geprüft.

## Verdacht je Modell

Relational sieht 31 beschriftete Exemplare je Symbol, Tabular 256. Die Merkmale erreicht Relational nur über den Graphen. Zu prüfen sind Kontext 10 000 und Nachbarn 0 gegen 32.

Forecast liest nur den Schluss. Der Sprung zwischen Geld und Brief steht in der Mikrostruktur, nicht im Verlauf des Schlusses. Die Schritte bis 148 Ticks sind auf Skalierung zu prüfen.

Anomaly normiert jedes Fenster auf Minimum und Maximum. Damit fehlt das Niveau der Schwankung, und der Fehler kann die Spanne nicht tragen. 39 der 40 Kanäle sind Nullen.

Diese Verdachte sind nicht gemessen.
