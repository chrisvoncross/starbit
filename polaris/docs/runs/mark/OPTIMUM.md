# Decke der Beine

Stand 2026-12-06. Das ist keine erwartete Rendite. Es ist die Summe der Beine auf einem Band, wenn jedes Bein von Extrem zu Extrem getroffen wird, die Gebühr 0 ist und der Stopp so weit ist wie das Bein selbst. Dieselbe Art Zahl wie ein Horizon-Optimum im Nachhinein: eine Decke. Sie ändert sich nicht, solange Band, Definition und Kappe dieselben bleiben.

## Band

BTC_USDT, symbol_id 187. `recv_ms` von 1796515464356 an, 28.800.000 ms, also 8 Stunden. Deals aus dem Helios-Snapshot, der an diesem Tag gelesen wurde. 124.025 Prints.

## Zwei Wenden

Die 200-ms-Umkehr ist `polaris.mark.reversal.reversals` mit `hold_ms = 200`. Ein Hoch gilt, wenn 200 ms vergehen, ohne dass ein späterer Print es überbietet. Das Tief ist das Spiegelbild. Der Weg eines Beins ist der Betrag der Preisdifferenz von einem bestätigten Extrem zum nächsten, geteilt durch den Preis des ersten.

Die 0,04 %-Wende ist die aus `horizon/indicators/turns/turns.js`, Schwelle 4 bp. Ein Hoch gilt erst, wenn der Preis 4 bp unter diesem Hoch war. Auf 15-s-Kerzen, Uhr `recv_ms // 15000`, Hoch und Tief der Kerze. Dieselbe Regel auf 30-s-Kerzen steht daneben.

## Einsatz

Aus `horizon/indicators/nordstern/nordstern.js`: Konto 2000, Risiko 0,01, Hebel höchstens 150.

Für ein Bein mit relativem Weg `f`:

```
hebel = min(150, 0.01 / f)
dollar = 2000 * hebel * f
```

Das ist `min(20, 2000 * 150 * f)`. Die vollen 20 beginnen bei `0.01 / 150 = 0,667 bp`. Darunter deckelt der Hebel. Getroffen heißt: der Gewinn in Dollar ist gleich diesem Einsatz. Nicht getroffen kommt in der Decke nicht vor.

## Ergebnis auf diesem Band

| Wende | pro Stunde | Bein, Median | Summe bp pro Stunde | Decke, Dollar pro Stunde |
| --- | ---: | ---: | ---: | ---: |
| 200 ms | 2666 | 0,90 bp | 3935 | 37.000 |
| 4 bp, 15-s-Kerze | 103 | 12,8 bp | 1646 | 2.100 |
| 4 bp, 30-s-Kerze | 54 | 17,7 bp | 1215 | 1.100 |

Die 200-ms-Decke ist das Mittel der gedeckelten Einsätze mal 2666. Der Einsatz im Median ist 20, im Mittel 13,95, weil 39 % der Beine unter 0,67 bp liegen. 61 % nehmen die vollen 20. Abstand der Extrema im Median: 1,1 s.

Die 15-s- und 30-s-Decken sind Anzahl mal 20, weil jedes dieser Beine über 0,67 bp liegt. Abstand im Median: 28 s und 56 s.

26 Mal mehr 200-ms-Beine als 15-s-4-bp-Wenden, aber nur etwa 2,4 Mal mehr Weg in bp. Die kurzen Beine laufen denselben Preis mehrfach ab.

## Was die Zahl nicht ist

Sie ist nicht der Ertrag einer Regel. Die Index-Schwelle aus `20261206T101804Z` trifft einen kleinen Teil der Prints, nicht jedes Bein. Sie ist nicht ein Stopp von einem Tick. Ein Tick von 0,1 bei dem in Nordstern gemessenen Spread von 0,013 bp trägt bei Hebel 150 etwa 0,40, nicht 20. Sie rechnet keine Gebühr, keine Warteschlange und keinen Fehlschuss.
