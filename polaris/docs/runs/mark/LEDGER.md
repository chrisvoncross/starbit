# Mark-Läufe

Jede Zeile ist ein Auftrag unter `polaris/docs/orders/` und ein Lauf unter `polaris/docs/runs/mark/`. Der Auftrag ist vor dem Lauf geschrieben. Die Zahlen stehen in `discover.txt` und `read.txt` des Laufs. Ein Fenster, das eine Lesung war, wird nicht noch einmal zur Wahl benutzt.

Die Markierung ist überall dieselbe, sobald sie gilt: ein Print zählt nur in der nahen Hälfte des Wegs zur nächsten Umkehr und mindestens 200 ms vor ihr. Die Umkehr ist die, deren Gegenlauf mindestens 200 ms hält. Basis ist der Anteil solcher Prints ohne Regel.

| Lauf | Auftrag | Fenster start, Länge | Satz | Lesung |
| --- | --- | --- | --- | --- |
| 20261206T083852Z | mark-2h | alte Karte, 2 h, 1 s-Takt, nur Preis | Paar 850/1000 Pearson | 0 Feuer |
| 20261206T085907Z | mark-prints | 1796499264356, 10 min | weiche Marke lead≥200, Pearson Volumen/Ask | 0 Feuer |
| 20261206T091105Z | derselbe Auftrag, neue Marke | dasselbe 10 min | Pearson, feuert auf jeder Zeile | 0,190 = Basis |
| 20261206T092029Z | Tail-Schnitte fehlen noch | dasselbe 10 min | fair_dp existiert | 12 Wenden, unter 20 |
| 20261206T092146Z | mark-prints | dasselbe 10 min | top_ask_last z≤0 | 0,277 gegen 0,190, 25 Wenden |
| 20261206T092518Z | mark-1h | 1796499264356, 1 h | index_dp z≤0, gewählt auf den ersten 60 % | roh 217/580 = 0,374 gegen 0,256, 70 Wenden, unter 100 |
| 20261206T093543Z | mark-against | 1796502864356, 10 min | nur Gegensignal | roh 49/216 = 0,227 gegen 0,273, 37 Wenden |
| 20261206T095148Z | mark-both | 1796503464356, 10 min | Gegensignal und äußere 5 % | kein Satz erreicht 50, Rohzahlen fehlen |
| 20261206T095400Z | derselbe Auftrag | dasselbe Fenster | derselbe Satz, Rohzahlen mitgeschrieben | breitester Satz feuert einmal |
| 20261206T095528Z | mark-both-median | 1796504064356, 10 min | Gegensignal und Median | Suche 63/152 = 0,41 auf 22 Wenden, keine Lesung |
| 20261206T100257Z | mark-frozen | 1796504664356, 1 h | der breiteste Satz von 095528Z, Schwelle fest | 751/2349 = 0,320 gegen 0,286, 261 Wenden |
| 20261206T100902Z | mark-step | 1796508264356, 1 h | letzter Preisschritt unter dem Median des Wegs | 1794/6718 = 0,267 gegen 0,267, 829 Wenden |
| 20261206T101238Z | mark-index | 1796511864356, 1 h | index_dp z≤0, Schwelle 0, fest | 507/1518 = 0,334 gegen 0,254, 161 Wenden |
| 20261206T101804Z | mark-index-tail | 1796515464356, 8 h | index_dp, untere 5 %, Schnitt nur aus dem Merkmal der ersten Stunde | 328/793 = 0,414 gegen 0,269, 159 Wenden |
| 20261206T105953Z | mark-index-room | 1796544264356, 9.547.371 ms | dieselbe Schwelle, fest bei −8,659, kein neuer Schnitt | 223 Feuer, davon 94 in der nahen Hälfte. Weg bis zum Extrem im Median 1,52 bp auf diesen 94, 0,80 bp auf allen Feuern. Gegenlauf zwischen Feuer und Extrem im Median 0. Weg schon gelaufen, Median 3,97 bp auf den 94. 73 % der 94 haben noch mindestens 0,67 bp vor sich |

Die Decke der Beine, ohne Regel, steht in `OPTIMUM.md`.

Davor, anderer Gegenstand: `polaris/docs/runs/span/20261205T172102Z`, Auftrag `first-90x90`. Gewinner `within:3000:net_bps > 13,8 bp`. Das ist die Größe der Bewegung, nicht ein Aufruf vor dem Extrem.

Nicht wieder lesen: die Fenster oben, und aus dem Span-Lauf `1796390040000:1796411515000`. Das letzte gemessene Ende ist `1796553811727`.

## Noch nicht gelaufen

Dieselbe Index-Schwelle −8,659, und nur solange der Weg seit dem letzten bestätigten Extrem höchstens 0,90 bp ist. Start nicht vor `1796553811727`. Das Band dafür fehlt. Die 3,97 bp der 94 setzen die 0,90 nicht.
