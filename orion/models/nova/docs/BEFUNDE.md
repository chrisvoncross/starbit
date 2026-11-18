# Befunde

Festgehalten am 2026-11-18. Ein Befund ist ein Fehler im Lauf des Kopfes und die Änderung, die ihn schließt. Die Zahl steht am Ende.

## Die Rolle ist der Schluss

Der Feed schreibt auf die Zeile die Stunde der Kerze, die gerade ankommt. Das ist die Antwort. Der Schluss, an dem die Zeile genommen wird, liegt schon im Ring.

Damit fiel die letzte Zeile der Lernstunde in die Lenkstunde und kam nicht in den Fit. Die letzte Zeile der Lenkstunde kam in die Prüfung.

`close_hour` ist die Stunde dieses Schlusses. `hour` bleibt die Datei der nächsten Kerze, der Ingress zählt daran weiter. Fit und Prüfung lesen `close_hour`.

## Eine volle Stunde hat 240 Kerzen

`2026-09-28T16` hat 21 Kerzen je Symbol. Der Beweis verlangt eine Stunde. `prove` bricht ab, wenn ein Symbol unter 200 Kerzen bleibt.

Der Lauf ist `2026-10-07T00`, `T01`, `T02`.

## Die Skala kommt aus dem Preis

`log_return` und `range_pct` sind Verhältnisse. Ohne Preiskanal bleibt die Skala 1, und der Kopf sagt rohe Ticks. Symbol 130 und Symbol 1 haben die Ticks 0.1 und 0.0001.

Der Spec dieses Laufs ist `log_return` als Verhältnis, `vwap` als Preis, `trade_count` als Stückzahl. Die Skala ist Median und MAD der Vwap-Ticks auf den letzten 16 Kerzen. Das Fenster ist 32. `read_hour` bekommt die zwei Symbole als Scan-Prädikat, vor dem Dekodieren.

## Eine Stimme im Fit

Die Prüfung ist der Pinball je Symbol, dann der ungewichtete Mittelwert. Der Fit nahm den Mittelwert über die Zeilen. Die größeren Tick-Abstände zogen den Gradienten.

Jede Zeile wiegt `1 / Anzahl ihres Symbols`. Der Fit minimiert dieselbe Stimme, die behält oder verwirft.

## Der Median ist der Start

Die Ausgabe ist die normalisierte Zahl mal die Skala. Darin liegt keine Konstante in Ticks. Der Median, gegen den gezählt wird, ist eine Konstante in Ticks. Der Kopf lag auf den Lernstunden über dieser Basis, bevor er die Prüfung sah.

Der Fit setzt die zwei Abstände auf den gewichteten Median und die lineare Abbildung auf null. Die Lernrate ist `1e-2` geteilt durch die mittlere Skala. Ein Schritt bleibt nur, wenn er die Lernstimme um mindestens `1e-4` senkt. Sonst bleibt der Median stehen.

## Zahl

Symbole 130 und 1. Ticks 0.1 und 0.0001, gelesen aus `2026-10-07T00`. Drei Dateien geöffnet und freigegeben. Der Fit sah nur Stunde 0. 480 Lenkzeilen blieben draußen. Die Naht ist die erste Kerze von `2026-10-07T01`.

Vierzig Schritte haben die Lernstimme nicht gesenkt. Lernstimme und Lernbasis sind beide 8.393229166666666.

| | Pinball |
| --- | --- |
| Kopf | 55.67991631799163 |
| Median der Lernstunde | 55.67991631799163 |
| Behalten | nein |

Ein Gleichstand behält nicht. Die drei Spalten haben auf dieser Uhr nichts unter den Median gedrückt. Auf der späteren Stunde liegt der Median von Symbol 130 bei etwa 112 Ticks, der mitgegebene Median der Lernstunde bei 1 Tick. Die Stimme ist der Mittelwert aus 1.518 (Symbol 1) und 109.842 (Symbol 130).
