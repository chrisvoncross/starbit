# Skalierung

Ziel: eine Regel, die jede Zahlenreihe umkehrbar skaliert. Ein kleiner Schritt bleibt sichtbar. Ein Ausreißer setzt die Skala nicht. Bewegte Reihen sind im Körper gleich laut. Eine flache Reihe bleibt ihre Zahl, nicht null und nicht eins. Die Regel aus Schritt 5 steht im Blick.

## Schritt 1

`messen.py` hat vier Formeln auf einem Stück verglichen. `pruefung.py` hat die Formen aus den Arbeiten plus Median/MAD auf zwei Stücken verglichen und den kleinsten Nachbarabstand maximiert. Protokoll: `ergebnis.txt`. 48 von 52 Reihen gleich, vier kippen. Zusammen waren die Sieger 26- bis 86-mal ungleich laut.

Das ist keine Lösung. Der weiteste Abstand belohnt die kleinste Skala. Median/MAD gewinnt, weil es weniger teilt, und der Ausreißer wird dadurch lauter.

## Schritt 2

Regel steht vor dem Lauf in `regel.py`.

Zwei Lautstärken, nicht eine zweite Teilung hinterher.

- `mad`: durch die MAD der gemappten Werte. Das ist die robuste Lautstärke. RevIN, R²-IN und R²-IN+ mit demselben Zentrum fallen dabei auf dieselbe Reihe, weil der innere Faktor sich wegkürzt. arXiv 2510.04667.
- `std`: durch die Streuung. Das macht die Körper leiser, sobald ein Ausreißer die Streuung besitzt.

Formen: Zentrum Median, Mittel, Minimum, kein Zentrum, dazu `asinh` davon. `asinh` um den Median ist die Johnson-Karte mit festem δ=1, ε=0. Die Form aus arXiv 2605.10823 mit gesuchtem δ, ε ist das nicht. Deren Suche braucht einen Vorhersageverlust. Den gibt es hier nicht.

Wahl innerhalb einer Lautstärke: legal, nicht brüchig (Skala springt ab 10 nach Abschneiden der äußeren 0,1 %), dann kleinerer Gipfel. Gipfel innerhalb 5 % gelten als gleich, dann gewinnt der weitere Körperabstand. Der innerhalb 1 % gilt als gleich, dann die einfachere Form.

Die Lautstärke mit dem größeren der beiden schlechteren Verhältnisse gewinnt. Schlechter heißt das Minimum aus Körper-Verhältnis und Gipfel-Verhältnis über die bewegten Reihen. Liegen die beiden Lautstärken innerhalb 5 %, gewinnt `mad`.

Bestanden heißt: beide Stücke wählen dieselbe Lautstärke, und das schlechtere Verhältnis ist auf beiden mindestens 0,1.

Eine flache Reihe wird nicht auf 1 gezogen. `asinh`, sonst `log1p`, sonst roh. Der absolute Fehler 1e-4 hat `asinh` auf großen Zeitstempeln fälschlich verworfen. Der relative Fehler liegt bei 1e-15. Legal ist, wer absolut unter 1e-4 liegt oder relativ unter 1e-9 bei Betrag über 1.

Quellen, die die Formen liefern, nicht dieses Band:

- RevIN, Kim et al. 2022. https://openreview.net/forum?id=cGDAkQo1C0p
- Vergleich der Fensterskalen. https://arxiv.org/html/2512.02833v2
- R²-IN, der feste Faktor 1,4826, R²-IN+. https://arxiv.org/html/2510.04667
- NoRIN, `asinh`, δ und ε nicht aus dem Fenster. https://arxiv.org/html/2605.10823

### Ergebnis Schritt 2

Lauf `regel.py`, Protokoll `regel.txt`. Selbstprüfung bestanden. Beide Stücke und beide Vorsilben wählen `mad`. Das schlechtere Verhältnis ist 1,3e-5. Die Latte 0,1 ist nicht bestanden.

Der Gipfel allein läge bei 0,19 und 0,18, also unter dem Faktor 10. Gefallen ist der Körperabstand. Der ist der Abstand zwischen benachbarten verschiedenen Werten. `depth_version` hat ihn bei 1,3e-5, `ticker_hold_vol` bei 1. Das ist die Packungsdichte, kein Lautstärkefehler. Ein Zähler mit hunderttausend Stufen und eine grobe Reihe kriegen denselben Abstand nur, wenn man den Zähler auseinanderzieht, bis sein Gipfel platzt. Die Gipfelregel verbietet genau das. Die Latte „gleiche Nachbarabstände über Reihen“ ist zurückgezogen. Sie misst die Packung, nicht die Skala.

Sechs bewegte Reihen haben unter `mad` keine Skala, weil mehr als die Hälfte der Drucke gleich ist und die MAD damit 0 ist: `deal_m`, `deal_o`, `deal_t`, `funding`, `ticker_funding_rate`, `ticker_high_24`. Die Streuung ist nicht 0. Die wenigen anderen Drucke sind der Inhalt. `std` kann sie skalieren. Sie fehlen in der `mad`-Zahl 40 von 46.

Drei Formnamen kippen, alle zwischen `asinh_mean` und `asinh_median`. Die Lautstärke kippt nicht.

Flach bleibt `asinh`. `funding_next_settle_ms` kommt bei 28,9 an, `funding_max_rate` bei 0,003, `funding_type` bei 0. Eine gemeinsame monotone Funktion legt die nicht in ein Band, ohne entweder die Zahl zu löschen oder benachbarte Zeitstempel zusammenfallen zu lassen.

## Schritt 3

Regel, fest vor dem Lauf: Hat die Reihe eine MAD über 0, Lautstärke `mad` wie in Schritt 2. Hat sie MAD 0 und Streuung über 0, Lautstärke `std`. Sonst flach, weiter `asinh`. Dieselbe Wahl des kleinsten Gipfels.

Bestanden heißt auf beiden Stücken: jede bewegte Reihe hat eine legale Form, die `mad`-Reihen haben danach MAD 1, die `std`-Reihen haben danach Streuung 1, das Gipfelverhältnis der `mad`-Reihen ist mindestens 0,1, und keine Reihe wechselt die Lautstärke zwischen den Stücken. Der Nachbarabstand ist kein Kriterium mehr. Formnamen dürfen kippen. Der Blick-Code bleibt unverändert.

### Ergebnis Schritt 3

Lauf `schritt3.py`, Protokoll `schritt3.txt`. Beide Stücke: keine fehlende Reihe, Streuung der gewählten Reihe ist 1, Gipfelverhältnis der `mad`-Reihen 0,186 und 0,175, keine Lautstärke kippt. `overall pass`.

Fünf Formnamen kippen. Die Regel wird pro Fenster neu gerechnet. Ein festgenagelter Name pro Reihe ist nicht das Ergebnis.

Was die Regel ist: Bewegt und MAD über 0, dann die Form mit dem kleineren Gipfel, nachdem die MAD der gemappten Werte auf 1 gezogen ist. Das ist fast überall `asinh` um den Median, bei den Zeitstempeln oft `asinh` um das Mittel. Bewegt und MAD gleich 0, dann dieselbe Wahl nach der Streuung. Das trifft die sechs Reihen, deren Mehrheit ein Wert ist. Flach bleibt `asinh` der Zahl.

Nicht gelöst und nicht in der Latte: flache Zahlen liegen bei 0, bei 0,003, bei 11 und bei 29. Die bewegen sich nicht, also gibt es keine eigene Streuung, durch die man sie gleich laut machen kann, ohne die Zahl selbst zu löschen.

Im Blick steht weiter `asinh((x−μ)/σ)`, und `asinh(x)` wenn die Streuung 0 ist. Diese Regel ist dort nicht eingebaut.

## Schritt 4

Der See reicht jetzt von 1796820060168 bis 1796826602960, etwa 109 Minuten. Schritt 3 hat davon zwei Fünf-Minuten-Stücke gesehen. Der Blick rechnet Mittel und Streuung aus allem, was bis zum Stempel auf dem Band liegt, nicht aus einem festen Fenster.

SAN (Liu, Wu, Wang, NeurIPS 2023) sagt, eine Statistik über die ganze Instanz ist zu grob, sobald die Verteilung im Fenster kippt. RevIN nimmt die Statistik aus dem Rückblick, nicht aus der ganzen Geschichte. Die zukünftige Slice-Statistik, die SAN mit einem kleinen Netz schätzt, wird hier nicht übernommen. Es gibt keinen Vorhersageverlust, an dem man sie festmachen könnte.

Regel vor dem Lauf, in `alles.py`. Dieselbe Formwahl wie Schritt 3. Verglichen werden Rückblicke von 5, 15, 30 und 60 Minuten und der ganze Vorspann. Gewertet wird alle 5 Minuten. Die letzte Minute des Fensters ist nicht in der Schätzung. Sie wird mit der fertigen Skala abgebildet. Eine bewegte Halteminute, deren MAD oder Streuung danach außerhalb [0,1, 10] liegt, ist veraltet. Ein Rückblick ist zulässig, wenn jedes seiner Fenster die Latte aus Schritt 3 besteht. Unter den zulässigen gewinnt die höhere Quote gültiger Halteminuten. Gleichstand: der kürzere Rückblick. Der Blick-Code bleibt bis zum Ergebnis unverändert.

### Ergebnis Schritt 4

3 575 351 Zeilen, 24 994 970 Drucke, 110 Minuten. Protokoll `alles.txt`.

| Rückblick | Fenster bestehen | Halteminute im Band | Form kippt |
| --- | --- | --- | --- |
| 5 min | 17 von 22 | 0,77 | 35 von 52 |
| 15 min | 20 von 20 | 0,55 | 37 von 52 |
| 30 min | 17 von 17 | 0,51 | 34 von 52 |
| 60 min | 11 von 11 | 0,42 | 7 von 52 |
| alles | 19 von 22 | 0,45 | 37 von 52 |

Die Vorauswahl nimmt 15 Minuten, weil 5 Minuten und der ganze Vorspann Fenster verlieren. Die Halteminute liegt oft knapp unter 0,1, nicht um Größenordnungen daneben. Der ganze Vorspann ist schlechter als 15 Minuten. Das trifft die Aussage von SAN auf diesem Band: eine Statistik über alles ist zu grob.

Zwei Mängel, keine Geschmacksfrage.

`ticker_high_24` ist flach. Die Streuung ist 2e-11, Staub von der Gleitkommazahl. Die Regel behandelt ihn als bewegt, teilt durch den Staub, und der Gipfel wird 2e15. Daran scheitert das Gipfelverhältnis.

`funding` hat vier Drucke. Die guten Formen haben Gipfel 1,6 und werden als brüchig verworfen, weil das Abschneiden von 0,1 % bei vier Punkten das Maximum löscht. Übrig bleibt die Form ohne Zentrum, Gipfel 27. Ein 0,1-%-Schwanz ist erst ab 1000 Punkten mindestens ein Punkt. Darunter ist der Test keiner.

## Schritt 5

Dieselben Fenster, derselbe Cache, dieselbe Auswahlregel. Neu, vor dem zweiten Lauf: eine Reihe mit MAD 0 und Streuung unter `max(1e-8 · |Median|, 1e-12)` ist flach. Brüchig wird nur ab 1000 Punkten geprüft. Sonst nichts.

### Ergebnis Schritt 5

Alle fünf Rückblicke bestehen jedes Fenster. Die Halteminute im Band: 5 Minuten 0,77, 15 Minuten 0,55, 30 Minuten 0,50, 60 Minuten 0,41, ganzer Vorspann 0,45. Die Auswahlregel nimmt 5 Minuten.

35 von 52 Reihen wechseln weiter den Formnamen. Die Regel rechnet ihn pro Fenster neu. 17 Mal ist eine Reihe im Fit flach und in der nächsten Minute nicht. Flache Zahlen bleiben ungleich laut.

Diese Regel steht in `hound/scale.py`. `patches` schätzt sie auf den letzten 5 Minuten. Ältere Drucke bleiben, auf dieser Skala. Die drei Tests zum Abstand von 100 und 108, zur kleinen Reihe neben der großen, und zur Spalte ohne Token sind danach grün.

## Schritt 6

Der See reicht jetzt bis 1796831942282, etwa 198 Minuten. Schritt 5 endete bei 1796826602960.

Vor dem Lauf, in `schritt6.py`, geprüft wird die Regel, die im Blick steht, nicht eine Kopie daneben.

Eine Halteminute ist verloren, wenn zwei verschiedene Rohwerte danach auf 8 Stellen zusammenfallen. Leiser als 0,1 ist kein Verlust: eine ruhige Minute darf leiser sein als das Fenster, aus dem die Skala kommt. Ein Formwechsel ist echt, wenn die beiden Skalen sich um mehr als 5 % im quadratischen Mittel unterscheiden. Liegt mehr als die Hälfte der Wechsel darunter, ist der Name Rauschen und die einfachere Form wird festgenagelt. Das ist hier noch nicht entschieden.

Vorlegbar ist das erst, wenn auf diesem Bestand jedes 5-Minuten-Fenster eine legale Skala hat, das Gipfelverhältnis der MAD-Reihen mindestens 0,1 bleibt, und mindestens 99 % der Halteminuten mit zwei verschiedenen Werten diese Verschiedenheit behalten. Eine einzelne 10 und eine einzelne 20 bleiben verschieden. Eine flache Reihe wird nicht auf 1 gezogen.

Depth geht auf diesem Bestand bis zu 13826 ms rückwärts. Die Live-Schranke bleibt 5974. Die Skalen-Lesung benutzt 13826, damit die Zeile nicht fehlt. `run.py` bleibt unverändert.

### Ergebnis Schritt 6

39 Fenster, 199 Minuten. Keine Reihe ohne legale Skala. Halteminuten mit zwei verschiedenen Werten: 1620 von 1620 bleiben verschieden, auch die 484 leisen. Der alte Ausreißer „nur 77 % im Band“ war eine ruhige Minute, kein Verlust.

Zwei Fenster verfehlen das Gipfelverhältnis 0,1. `deal_ts_ns` steht nach einem `asinh` bei 14,6, `deal_o` bei 1. Das ist nicht ein einzelner Ausreißer: die Deals liegen über 231 Sekunden, viele Stempel sind doppelt, der robuste Körper ist eng, die Enden bleiben weit. Ein zweites `asinh` auf derselben Reihe bleibt verschieden und senkt den Gipfel auf 3,8. Ob das auf jedem Fenster die Latte hält, ist noch nicht gemessen.

439 Formwechsel, 238 davon unter 5 % Unterschied. Das Festnageln ist zurückgestellt, bis der Gipfel steht. Sonst bleibt die laute Uhr bei 14,6.

Flaches `|asinh|` von 1,9e-5 bis 28,9, dazu 39 Nullen. Eine einzelne 10 und eine einzelne 20 bleiben verschieden. Gleich laut und die Zahl selbst zugleich geht nicht.

## Schritt 7

Dieselbe Auswahl, eine Form dazu: `asinh` vom robusten `asinh`, dann wieder auf MAD 1. Übernommen nur, wenn der zweite Lauf keine illegale Reihe hat, das Gipfelverhältnis überall mindestens 0,1 ist, und mindestens 99 % der Halteminuten verschieden bleiben. Cache von Schritt 6, kein neues Lesen.

### Ergebnis Schritt 7

`windows 39 legal_fail 0 peak_fail 0`. Halteminuten 1620 von 1620 verschieden, die 859 leisen auch. Formwechsel 1583, davon 79 unter 5 %, also 5 %. Die einfache Form wird nicht festgenagelt. Der Wechsel ist ein anderer Wert, kein Namensrauschen. Die Tests für 10 gegen 20, für 100 und 108, und für die kleine Reihe bleiben grün.

Flach ist unverändert: `|asinh|` von 1,9e-5 bis 28,9. Das ist die offene Kante, kein Versehen. Eine Skala, die jede flache Zahl auf dieselbe Lautstärke zieht, macht 10 und 20 gleich.

## Anhang: Angriff auf Schritt 7

Die Regel und der Blick bleiben unverändert. Nur Cache von Schritt 6, kein neues Lesen.

### Vermutung, vor dem Lauf

Schritt 6 und 7 bilden nur die nächste Minute ab. `look.patches` bildet aber jeden älteren Druck auf dem Band mit der Skala der letzten 5 Minuten ab, und das Band in `along.py` wächst über die ganze Fahrt. Zwei Lücken folgen daraus.

1. Liegt der Körper eines Fensters eng und ein alter Druck viele Skalen davon, drückt das doppelte `asinh` benachbarte alte Werte unter 1e-8 zusammen. Am ehesten trifft das eine Uhr, weil ihr alter Wert linear mit der Zeit vom Zentrum wegläuft.
2. Die MAD zählt Drucke, nicht Werte. Ein einzelner Sweep mit vielen Fills im selben Millisekundenstempel kann die halbe Reihe sein. Dann setzt ein Ereignis die Skala. Der Brüchigkeitstest sieht das nicht: er läuft erst ab 1000 Punkten und schneidet die Ränder ab, nicht den Haufen in der Mitte.
3. Schritt 6 überspringt eine im Fit flache Reihe vor der Halteprüfung. Eine flache Skala mit bewegter Halteminute ist ungeprüft.

Gebrochen heißt: zwei Rohwerte, die mehr als 1e-8 auseinanderliegen, fallen im Blick auf 8 Stellen zusammen, oder ein einzelnes Ereignis setzt die Skala einer bewegten Reihe.

### Lauf

`angriff.py`, Protokoll `angriff.txt`. Fenster alle 5 Minuten, Fit auf den letzten 5 Minuten wie im Blick, abgebildet wird alles davor plus das Fenster. `angriff_deal.py`, Protokoll `angriff_deal.txt`, rechnet das schlimmste Fenster durch `look._fit` und `scale.apply` nach, Linie 1796830860167, letzte Millisekunde von Minute 179.

### Ergebnis

Gebrochen, an einer Stelle, durch einen Mechanismus.

Fenster Minute 175 bis 179, `deal_ts_ns` und `deal_cts_ns`. 91 Drucke, 41 verschiedene Werte über 292 Sekunden. 51 Drucke liegen auf zwei benachbarten Millisekunden, 39 auf …628483 und 12 auf …628482. Das ist ein Sweep. Der Median liegt in ihm, die MAD ist 1 000 192 ns, also 1 ms. Die MAD der verschiedenen Werte wäre 7,1e10 ns, 71 Sekunden. Gewählt wird `asinh2_median`, Gipfel 4,1, legal auf dem Fit.

Im Fenster selbst: 1 ms im Sweep wird 1,0 im Blick, eine Sekunde 60 bis 100 Sekunden daneben wird 1,0e-3 bis 1,8e-3. Der Rest der Uhr ist pro Zeiteinheit rund 5e5-mal leiser als der Sweep. Der Gipfel 4,1 verdeckt das.

Auf dem Band davor: 1523 verschiedene Stempel, ein Paar fällt zusammen. 1796821557603 ms und 1796821557604 ms, 151 Minuten vor dem Zentrum, landen beide auf −4,41565571. Der Abstand im Blick ist 8,3e-9. Mit `asinh_median`, der Form vor Schritt 7, ist er 1,25e-7 und das Paar bleibt verschieden. Die Kollision kommt also mit der Form aus Schritt 7.

Dasselbe Muster, ohne Kollision auf dem Band: Fenster bis Minute 115, 44 von 87 Deal-Drucken auf zwei Werten, MAD 1 ms gegen 57 Sekunden über die Werte. Insgesamt besitzen Wiederholungen in 5 von 1583 bewegten MAD-Fits die MAD (MAD der Drucke unter 1 % der MAD der Werte): diese vier Uhr-Fits und `ticker_hold_vol` bis Minute 170 (64 von 90 Drucken auf zwei Werten, 7 gegen 1057).

Die anderen 37 Fenster haben auf dem ganzen Band davor keine Kollision. Flache Fits mit bewegter Halteminute: 3, alle 3 bleiben verschieden. Lücke 3 ist gemessen und hält.

Was das nicht widerlegt: Legalität auf jedem Fit, 1620 von 1620 Halteminuten verschieden, Gipfelverhältnis mindestens 0,1. Das stimmt weiter. Widerlegt ist „ein Ausreißer setzt die Skala nicht“ für eine Reihe, deren Ausreißer ein Haufen gleicher Drucke ist, und „verschiedene Rohwerte bleiben verschieden“ für das, was der Blick tatsächlich ausgibt, sobald das Band länger als das Fenster ist. Die Minuten-Fächer treffen das Fenster des Blicks auf 1 ms. Die Nachrechnung durch `look._fit` gibt dieselben Zahlen.

Keine Regeländerung hier. Ob die MAD über verschiedene Werte oder nach Stempel entdoppelt gerechnet werden soll, ist eine neue Regel und braucht einen eigenen Lauf.

### Abnahme

Der Bruch gilt. Nachgerechnet: Fit `asinh2`, Skala 1 000 192 ns, zwei Stempel 1 ms auseinander, 151 Minuten vorher, beide auf −4,41565571. Mit einem `asinh` bleiben sie auseinander. Schritt 7 hat den Gipfel der nächsten Minute geschlossen und die alten Drucke zusammengeklebt. Die Latte von Schritt 7 bleibt für Fit und nächste Minute stehen. Sie gilt nicht für das Band, das der Blick damit skaliert. Die Regel in `scale.py` bleibt stehen, bis ein eigener Lauf die MAD ohne den Haufen gleicher Drucke misst.

## Schritt 8

Vor dem Lauf. Zwei Änderungen, sonst dieselbe Auswahl.

Die Lage und die Skala einer Form kommen aus den verschiedenen Werten, Abstand über 1e-8. Ein Sweep zählt einmal. Jeder Druck bleibt im Blick.

Eine Form, die zwei verschiedene Werte auf dem Band bis zum Fenster auf 8 Stellen zusammenlegt, ist nicht legal. Das gilt für das Fit und für alles davor. Die Zahlen dazu kommen nur aus dem Fenster.

Bestanden heißt: kein Fenster legt das bekannte Paar 1796821557603 und 1796821557604 zusammen, keine gewählte Form hat eine solche Kollision auf ihrem Band, das Gipfelverhältnis der MAD-Reihen bleibt mindestens 0,1, die Halteminuten bleiben verschieden, und eine einzelne 10 und 20 bleiben verschieden. Cache von Schritt 6.

### Ergebnis Schritt 8

Lauf `schritt8.py`, Protokoll `schritt8.txt`. Dieselbe Fensterung wie Schritt 6: Fit auf vier Minuten, die fünfte ist die Halteminute. Selbstprüfung: ein Sweep aus 80 gleichen Drucken setzt die Skala nicht, sie ist 50. Eine einzelne 10 und 20 bleiben verschieden.

39 Fenster. Kollisionen auf dem Band 0. Das Paar fällt in keinem Fenster zusammen. Legal 0 verfehlt. Gipfel 0 verfehlt. Halteminuten 1620 von 1620. Bestanden.

Die fünf Fits, in denen Wiederholungen die alte MAD besessen haben: die Skala ist jetzt die der verschiedenen Werte. Deal-Uhr bis Minute 180, Druck-MAD 1,0e6 ns, Skala 5,73e10 ns, Form `asinh2_median`, Gipfel 1,60. Dieselbe Uhr auf dem Fünf-Minuten-Band des Blicks, 91 Drucke, 41 Werte, Skala 7,11e10 ns, Gipfel 1,55. Die gespeicherten Stempel, Abstand 999936 ns, landen auf −3,03769755 und −3,03769753. Bis Minute 115 ist die Druck-MAD 0, die Art also `std`, die Skala 3,99e10 ns, das Paar bleibt auseinander. `ticker_hold_vol` bis Minute 170, Druck-MAD 0, Skala 976,5, Form `median`.

Das zweite `asinh` gewinnt die Deal-Uhr weiter. Es klebt das Paar nicht mehr, weil die Skala die 71 Sekunden der Werte ist und nicht die 1 ms des Sweeps. Flache Zahlen bleiben ungleich laut. Das ist dieselbe offene Kante wie nach Schritt 7.

## Anhang: Angriff auf Schritt 8

Regel, Blick und `run.py` bleiben unverändert. Nur Cache von Schritt 6.

### Vermutung, vor dem Lauf

Schritt 8 prüft die Trennung auf 8 Stellen, in float64, an den Fächern von Schritt 6, und nur für bewegte Reihen. Vier Stellen, an denen der Blick trotzdem zwei verschiedene Rohwerte zusammenlegen kann:

1. `net.see` legt die Werte als `float32` ab. Ein Abstand von 1e-8 überlebt das nicht: die Stufe von float32 ist 1,2e-7 bei Betrag 1 bis 2 und 2,4e-7 bei 2 bis 4. Das bekannte Paar liegt bei −3,0377 mit Abstand 2e-8. Es fällt im Netz zusammen. Alte Stempel der Uhren, die das doppelte `asinh` weit draußen staucht, fallen in Mengen zusammen.
2. Ist eine Reihe im Rückblick flach, gibt `parameters` `asinh` der Zahl zurück, ohne `past` anzusehen. Liegen frühere verschiedene Werte näher als etwa 1e-8 mal ihr Betrag beieinander, fallen sie zusammen. Das trifft Uhren und Zähler, wenn ihr Rückblick einen einzigen Wert hat.
3. Die Staubgrenze `1e-8·|Median|` ist bei einer ns-Uhr 18 Sekunden. Eine Uhr mit Druck-MAD 0 und Streuung unter 18 Sekunden gilt als flach, obwohl ihre Werte sich bewegen. Dann bleibt `asinh` (Kollision) oder der Rohwert um 1,8e18.
4. Findet keine Form eine legale Trennung, fällt `parameters` auf `_flat` der Fensterwerte zurück, ebenfalls ohne `past`.

Geprüft wird jeder Rückblick, den der Blick für Deal, Ticker, Index, Fair und Funding benutzt: eine Linie an jedem Druck und an jedem Druck plus 300 000 ms, Stempel aus dem `*_ts_ns` der Reihe, weil der Cache den Empfangsstempel nicht hält. Depth an den Fünf-Minuten-Grenzen. Dazu das bekannte Paar durch `look._fit` auf beiden Schnitten, und Halteminuten und Gipfel auf den Fächern von Schritt 6, selbst gerechnet.

Gebrochen heißt: zwei Rohwerte mit Abstand über 1e-8 auf dem Band bis zur Linie fallen im Blick auf 8 Stellen zusammen (Vermutung 2 bis 4), oder in dem `float32`, das `net.see` erhält (Vermutung 1). Eine Halteminute, die zusammenfällt, oder ein Gipfelverhältnis unter 0,1 zählt auch.

### Ergebnis, erster Lauf

`angriff8.py`, Protokoll `angriff8.txt`.

Das Paar durch `look._fit`, Linie 1796830860167, auf dem Minutenschnitt und auf dem Schnitt nach Börsenstempel in ms: beide Male 91 Drucke, 41 Werte, `asinh2`, Skala 7,1107e10, Blick −3,0376975547532377 und −3,037697530345472, Abstand 2,44e-8. Auf 8 Stellen getrennt. Als `float32` beide −3,0376975536346436. Das Netz sieht einen Wert.

Auf 8 Stellen hält die Regel überall. Kein Rückblick von Deal, Ticker, Index, Fair, Funding (zusammen rund 120 000 Rückblicke über alle Reihen), kein Depth-Schnitt legt zwei Werte zusammen. Vermutung 2 bis 4 treffen auf diesem Band nicht: flache Rückblicke mit Vergangenheit kommen vor (`ticker_low_24` 7313, `ticker_high_24` 5092, `ticker_funding_rate` 820), keiner klebt. Eine Uhr, die durch die Staubgrenze flach wird, kommt nicht vor. Der Rückfall ohne Form kommt nicht vor. Die Deal-Uhr mit Druck-MAD 0 läuft zweimal als `std`, nicht flach. Halteminuten auf den Fächern von Schritt 6: 1620 von 1620 auf 8 Stellen und in `float32`. Gipfelverhältnis schlechtestes 0,278 bei Minute 115, kein Fenster unter 0,1.

In `float32` bricht es. Depth an den Fünf-Minuten-Schnitten: 105 von 351 Fits legen Werte zusammen. `depth_version` bis Minute 199, `asinh2`, Skala 17 980: 4 206 065 von 6 999 044 verschiedenen Versionen fallen auf einen Nachbarn, zum Beispiel 30304583528 und 30304583529. Deal-Uhren: 2415 von 3245 Rückblicken, bis zu 20 Stempel, zum Beispiel 1796820278565 und 1796820278566 ms unter der Linie 1796831881816. `deal_trade_id`: 1414 Rückblicke, bis zu 169 von 1910 Ids. `ticker_amount24`: 22 Rückblicke, je ein Paar. Die Stelle ist überall dieselbe: das doppelte `asinh` staucht die alten Werte unter die Stufe von `float32`, und der Legalitätsschnitt auf 8 Stellen sieht das nicht.

### Vor dem zweiten Lauf

Gibt es auf den schlimmsten Fällen eine Form, die in `float32` auf dem ganzen Band trennt, auf dem Fit legal ist und deren Gipfel das Verhältnis 0,1 nicht reißt? Geprüft werden alle acht Formen auf `depth_version` bis Minute 199, `deal_ts_ns` unter Linie 1796831881816 und `deal_trade_id` unter Linie 1796830756817. Gibt es keine, ist der Bruch eine Grenze von `float32` und kein Fehler der Wahl. Gibt es eine, wählt die Regel falsch, weil ihr Schnitt feiner ist als das, was das Netz hält. Dazu die Skalen der fünf früher wiederholungsbesessenen Fits.

### Ergebnis, zweiter Lauf

`angriff8_form.py`, Protokoll `angriff8_form.txt`.

`depth_version`, Minuten 194 bis 198, 6 999 044 Werte auf dem Band. `median` und `mean`: legal, nicht brüchig, Gipfel auf dem Fit 2,0, in `float32` keine Kollision. Die kleinste MAD-Spitze im Schnitt ist 1,454, das Verhältnis bleibt 0,73. `asinh_median` legt 2 051 203 zusammen, `asinh2_median` 4 206 065. Die Regel nimmt `asinh2`, weil der Gipfel 1,46 kleiner ist und 8 Stellen trennen.

`deal_ts_ns` unter Linie 1796831881816: `median` Gipfel 2,12, `float32` 0. `asinh_median` 7, `asinh2_median` 20.

`deal_trade_id` unter Linie 1796830756817: keine Form hält beides. Was in `float32` trennt (`median`, `mean`, `asinh_mean`, `min`), hat Gipfel 851 bis 2437 gegen eine kleinste Spitze von 1,344. Was den Gipfel hält, klebt.

Die fünf früher wiederholungsbesessenen Fits: Deal-Uhr bis 180, Haufen 39 von 84, Druck-MAD 1,0e6, Skala 5,7343e10. Deal-Uhr bis 115, Haufen 39 von 77, Druck-MAD 0, Art `std`, Skala 3,9929e10. `ticker_hold_vol` bis 170, Haufen 38 von 71, Skala 976,5. Ein Haufen gleicher Drucke setzt die Skala nicht mehr. Er entscheidet nur noch zwischen MAD und Streuung als Einheit.

Schluss: Die Regel hält ihre eigene Latte auf 8 Stellen auf jedem Rückblick, den ich bauen konnte. Sie liefert dem Netz die Verschiedenheit nicht, weil `net.see` auf `float32` rundet und der Schnitt auf 8 Stellen feiner ist. Bei `depth_version` und der Deal-Uhr gibt es eine Form, die in `float32` trennt und die Latte hält. Die Wahl ist dort also falsch, nicht nur durch `float32` begrenzt. `asinh2` allein zurückzunehmen hilft nicht: `asinh_median` klebt auch. Bei `deal_trade_id` ist es eine Grenze von `float32` gegen den Gipfel. Keine Änderung an Regel oder Blick in diesem Durchgang.

Offen und nicht als Bruch gezählt: der Gipfel wird nur auf dem Fit gemessen. Auf dem Band davor stehen alte Drucke unter affinen Formen weit draußen, `ticker_hold_vol` bis 9787, `ticker_volume24` 880, `ticker_amount24` 857.

### Abnahme

Der Bruch gilt. Nachgerechnet: die beiden Blickwerte −3,0376975547532377 und −3,037697530345472, Abstand 2,44e-8, werden in `float32` beide −3,0376975536346436. Die Stufe von `float32` bei Betrag 3 ist 2,38e-7. `net.see` legt die Werte als `float32` ab. Der Schnitt auf 8 Stellen ist feiner, als das Netz hält.

Schritt 8 bleibt stehen für das, was er gemessen hat. Verschiedene Werte setzen die Skala. Auf 8 Stellen klebt kein Rückblick, den der Angriff gebaut hat. 1620 von 1620 Halteminuten bleiben verschieden, auch in `float32`. Das Gipfelverhältnis bleibt mindestens 0,1.

Was nicht steht: das Netz sieht diese Werte verschieden. Bei `depth_version` und der Deal-Uhr nimmt die Regel `asinh2`, obwohl `median` in `float32` trennt und das Gipfelverhältnis hält. `asinh` allein klebt dort auch. Bei `deal_trade_id` hält keine Form beides. Die Regel in `scale.py` bleibt, bis ein eigener Lauf die Legalität in `float32` misst. Flache Zahlen bleiben ungleich laut.

## Schritt 9

Vor dem Lauf. Eine Form ist nur legal, wenn verschiedene Werte auf dem Fit und auf dem Band davor auch als `float32` verschieden bleiben. `net.see` legt den Blick so ab. Dieselbe Auswahl sonst: kleinster Gipfel, innerhalb 5 % gleich, dann der weitere Körper, innerhalb 1 % gleich, dann die einfachere Form. Brüchig erst ab 1000 Punkten. Eine flache Reihe bleibt `asinh`, sonst `log1p`, sonst roh.

Bestanden heißt: das Paar 1796821557603 ms und 1796821557604 ms ist in `float32` verschieden, `depth_version` bis Minute 199 klebt in `float32` nicht, keine gewählte Form klebt auf ihrem Band in `float32`, das Gipfelverhältnis bleibt mindestens 0,1, die Halteminuten bleiben in `float32` verschieden, eine einzelne 10 und 20 bleiben verschieden. Eine Reihe, für die keine Form beides hält, ist nicht bestanden. Cache von Schritt 6. Der Schnitt sitzt für diesen Lauf im Wähler. Er bleibt nur, wenn die Latte hält.

### Ergebnis Schritt 9

Lauf `schritt9.py`, Protokoll `schritt9.txt`. Selbstprüfung und die drei Blick-Tests bestanden. Der Schnitt ist danach wieder aus dem Wähler.

Das Paar ist in `float32` verschieden. Form `mean`, Gipfel 2,24, Skala 8,77e10. `depth_version` bis Minute 199: `median`, Gipfel 2, 6 999 044 Werte, in `float32` keiner zusammen. Kollisionen auf dem Band 0. Halteminuten 1620 von 1620. Legal 0 verfehlt.

Nicht bestanden. Drei Fenster reißen das Gipfelverhältnis, jedes Mal `deal_trade_id` mit `asinh_mean`. Minute 140: Gipfel 1221 gegen 1,0, Verhältnis 0,00082. Minute 155: 822 gegen 1,42. Minute 180: 894 gegen 1,34. Die Formen, die den Gipfel klein halten, kleben in `float32`. Die Form, die in `float32` trennt, ist auf dem Fit hundert- bis tausendmal lauter als die leiseste MAD-Reihe.

Beides zugleich gilt auf diesem Band nicht für jeden Bestandteil. Der Wähler bleibt der von Schritt 8. Eine Abnahme als optimale Skala für alle Bestandteile gibt das nicht her.

## Schritt 10

Vor dem Lauf. Die acht Formen sind nicht die Menge aller Skalen.

Für eine affine Abbildung `(x - Mitte) / Skala` kürzt sich die Skala aus der `float32`-Bedingung. Eine Lücke `g` bleibt genau dann verschieden, wenn der weiteste Rohwert von der Mitte näher liegt als `g · 2^23`. Das hängt nicht vom Gipfel ab. Unter den monotonen Abbildungen hat die lineare an ihrem flachsten Punkt die größte Steigung, wenn der Gipfel festliegt. Liegt die Spanne über dieser Grenze, trennt keine monotone Skala in `float32`. Liegt sie darunter, darf die Skala den Gipfel des Fits auf 2 setzen, statt durch die MAD zu teilen. Der Gipfel 800 bis 1200 ist dann die MAD, nicht die Mathematik.

Geprüft wird auf dem Cache von Schritt 6, an `deal_trade_id`, `depth_version` und den Deal-Uhren: halbe Spanne gegen `2^23` mal die kleinste Lücke, und eine Spannen-Skala mit Fit-Gipfel 2 neben den acht Formen. Legal bleibt, wer in `float32` auf dem Band trennt. Gewonnen hat der kleinere Fit-Gipfel.

Bestanden heißt dieselbe Latte wie Schritt 9. Zusätzlich wird der Gipfel des ganzen Bandes mitgeschrieben. Er ist nicht die Latte. Eine Reihe über der `float32`-Grenze ist eine Grenze, kein offener Versuch.

### Ergebnis Schritt 10

Lauf `schritt10.py`, Protokoll `schritt10.txt`. Kein Abschluss der acht Formen. Die Latte hält, wenn die lineare Skala mit Fit-Gipfel 2 mitwählen darf.

`deal_trade_id`: die Belastung `|x-Mitte| / Lücke` liegt bei 1,59e6 bis 2,06e6, unter 2^23. Form `span`, Fit-Gipfel 2, Gipfel des Bandes 67 bis 128. Der Gipfel 1221 war die MAD.

`depth_version` bis Minute 199: Belastung 7,00e6, unter der Grenze. Form bleibt `median`, Fit-Gipfel 2, Band 389.

Deal-Uhr, Minuten 175 bis 179: Belastung 1,04e7, über 2^23. Die hinreichende Grenze sagt, keine affine Skala müsse trennen. Dieser Schnitt trennt trotzdem, Form `span`, Fit-Gipfel 2, Band 131.

39 Fenster. Kollisionen in `float32` 0. Legal 0 verfehlt. Gipfel 0 verfehlt. Halteminuten 1620 von 1620. Der lauteste Druck auf einem Band liegt bei 2089, Minute 40, `ticker_hold_vol`, Form `median`, Fit-Gipfel 1,22. Das ist der alte affine Ausläufer, nicht die Spannen-Skala.

Die Spannen-Skala steht im Wähler. Ein ferner Punkt des Fits setzt sie. Flache Zahlen bleiben ungleich laut. Gleich laut auf dem ganzen Band ist das nicht.

## Anhang: Angriff auf Schritt 10

Regel, Blick und `run.py` bleiben unverändert. Nur Cache von Schritt 6.

### Vermutung, vor dem Lauf

1. Trennt keine Form das Band in `float32`, gibt `_pick` „none“ zurück und `parameters` fällt auf `_flat` der Fensterwerte. `_flat` sieht `past` nicht und prüft nur 8 Stellen in float64. Bei der Deal-Uhr wird dann `asinh` und `log1p` auf dem Fit verworfen und der Rohwert um 1,8e18 bleibt stehen. Als `float32` hat der eine Stufe von 2^37 ns, rund 137 Sekunden. Ganze Minuten von Stempeln fallen zusammen. Die Belastung der Uhr liegt schon bei Minute 180 über 2^23 und wächst, je weiter das Zentrum vom alten Band wegläuft. Erwartet: mindestens ein Rückblick der Deal-Uhr, in dem das passiert.
2. Der flache Pfad sieht `past` und `float32` nicht. `ticker_hold_vol` ist in manchen Rückblicken flach, liegt bei 1,68e6 und bewegt sich in ganzen Kontrakten. `asinh` davon ist etwa 15, die `float32`-Stufe dort 9,5e-7, eine Stufe von 1 Kontrakt ist 6e-7. Frühere Werte, die um 1 auseinanderliegen, fallen zusammen.
3. `span` lässt den fernsten Punkt des Fits die Skala setzen. Der Körper wird leiser. Gezählt als Bruch nur, wenn er in `float32` oder auf 8 Stellen zusammenfällt. Sonst wird die MAD des Körpers unter `span` mitgeschrieben.
4. `schritt10.py` wählt mit einer eigenen Kopie des Wählers. Die Kopie prüft für `span` den Rückbau nicht und überspringt flache Fits. Gezählt wird jeder Rückblick, in dem die installierte Wahl und die Kopie verschieden sind.

Geprüft wird wie im Anhang zu Schritt 8: jeder Rückblick von Deal, Ticker, Index, Fair, Funding mit Linien an jedem Druck und jedem Druck plus 300 001 ms, Stempel aus dem eigenen `*_ts_ns`. Depth an den Fünf-Minuten-Schnitten. Halteminuten und Gipfelverhältnis auf den Fächern von Schritt 6, selbst gerechnet. Bewertet wird, was `parameters` tatsächlich zurückgibt, einschließlich des flachen und des Rückfallpfads.

Gebrochen heißt: zwei Rohwerte mit Abstand über 1e-8 auf dem Band bis zur Linie fallen im Blick auf 8 Stellen oder als `float32` zusammen, eine Halteminute fällt zusammen, oder ein Gipfelverhältnis liegt unter 0,1.

### Ergebnis, erster Lauf

`angriff10.py`, Protokoll `angriff10.txt`.

Gebrochen, durch Vermutung 1, aber an der Depth-Uhr, nicht an der Deal-Uhr.

Depth an den Fünf-Minuten-Schnitten bis 185, 190 und 195: `depth_ts_ns` und `depth_cts_ns` haben keine Form, die das Band in `float32` trennt. `parameters` fällt auf `_flat` der Fensterwerte und gibt den Rohwert zurück, affin mit Mitte 0, Skala 1. Der Blick ist dann der ns-Stempel um 1,8e18, als `float32` mit Stufe 2^37 ns. Bis 195 fallen bei `depth_cts_ns` 429 591 von 429 677 verschiedenen Stempeln auf einen Nachbarn, bei `depth_ts_ns` 397 237 von 397 323. Beispiel 1796820060050 und 1796820060052 ms. Die Latte von Schritt 10 sieht das nicht: sie wertet Fits auf vier Minuten, und dort trennt noch eine Form.

Die Deal-Uhr liegt in 752 von 3245 Rückblicken über 2^23 und trennt trotzdem in jedem. Das Paar 1796821557603/604 ms liegt unter Linie 1796830860167 bei −112,83, Abstand 1,235e-5, zwei `float32`-Stufen. Durch `look._fit` auf beiden Schnitten dasselbe.

Sonst hält es. Rund 120 000 Rückblicke über Deal, Ticker, Index, Fair, Funding: 0 Kollisionen auf 8 Stellen, 0 in `float32`. Flache Rückblicke mit bewegter Vergangenheit kommen vor (`ticker_high_24` 5092, `ticker_funding_rate` 820, `ticker_hold_vol` 151), keiner klebt. Vermutung 2 trifft auf diesem Band nicht. Halteminuten 1620 von 1620. Gipfelverhältnis schlechtestes 0,451 bei Minute 150. Installierter Wähler und Kopie in `schritt10.py` wählen in keinem Fit verschieden. Die Kopie überspringt 282 flache Fits.

`span` drückt den Körper, ohne zu kleben: die MAD des Körpers fällt bei `deal_trade_id` bis 0,0006, bei `ticker_hold_vol` 0,0013, bei `ticker_high_24` 0,0038. Gezählt nicht als Bruch. Die Reihe mit MAD 1 ist unter `span` keine Zusage mehr.

### Vor dem zweiten Lauf

Wie weit reicht der Rückfall bei der Depth-Uhr, und gibt es dort eine Wahl, die weniger zusammenlegt als der Rohwert? Gemessen werden alle Minutenschnitte von 150 bis 199 für `depth_ts_ns` und `depth_cts_ns`, auf 195 jede der neun Formen mit ihrer Zahl an `float32`-Kollisionen auf dem Band, und derselbe Schnitt durch `look._fit` mit Stempeln am Minutenanfang. Erwartet: der Rohwert legt fast alles zusammen, `median` oder `span` nur wenige Paare am alten Rand.

### Ergebnis, zweiter Lauf

`angriff10_depth.py`, Protokoll `angriff10_depth.txt`.

Ab dem Schnitt bis Minute 182 fällt die Depth-Uhr in 28 von 100 Minutenschnitten (182 bis 197, beide Uhren) auf den Rohwert. Davor trennt `span` oder `median` jeden Schnitt. Die Belastung steigt dabei gleichmäßig von 8,9e6 bei 150 auf 1,18e7 bei 199. Ob eine Form trennt, hängt über 2^23 an der Lage im Binärbereich, nicht an der Belastung allein: 192, 194, 198 und 199 trennen wieder.

Auf dem Schnitt bis 195, `depth_ts_ns`, 397 323 Stempel auf dem Band: `span` legt 854 zusammen, `min` 3408, `mean` 3822, `median` 3962, `asinh_mean` 79 552, `asinh_median` 90 480, `asinh2_median` 168 286. Der Rückfall auf den Rohwert legt 397 237 zusammen. Durch `look._fit`, Linie 1796831760167, Stempel am Minutenanfang: 7 018 469 Drucke, Parameter `('affine', 0.0, 1.0, 1.0)`, 397 323 verschiedene Stempel kommen als 86 verschiedene `float32`-Werte heraus. Der Blick dieser Reihe ist der Rohwert um 1,8e18.

Der Rückfall ist auf diesem Band die schlechteste aller Wahlen. Jede der Formen, die er ersetzt, hätte weniger als ein Viertel davon zusammengelegt, `span` weniger als 0,3 %.

### Vor dem dritten Lauf

`net.see` rechnet `embed(id) * look(v)` und danach `LayerNorm`. Ist `look.bias` null, ist `look(v) = v·w`, und `LayerNorm(v·u)` hängt für `|v|` weit über `sqrt(eps)/σ(u)` nur vom Vorzeichen von `v` ab. Dann sind alle Blickwerte einer Reihe mit gleichem Vorzeichen außerhalb eines schmalen Bandes um 0 für die Schlüssel der ersten Schicht gleich. `last.pt` hat keine `look`-Gewichte, ein neues Netz beginnt mit Bias 0. Gemessen wird an einem frischen `Net` mit Saat 0: wie viele verschiedene Schlüssel der ersten Schicht 1000 verschiedene Blickwerte einer Reihe ergeben, auf einem Gitter von −3 bis 3 und auf dem echten Blick von `depth_version` bis Minute 199. Erwartet: zwei Schlüssel plus die wenigen Werte nahe 0.

### Ergebnis, dritter Lauf

`angriff10_see.py`, Protokoll `angriff10_see.txt`.

Frisches `Net`, Saat 0, `look.bias` 0. `last.pt` hat keine `look`-Gewichte, `keep.py` lädt streng. Mit dem heutigen Netz beginnt ein Lauf also ohne diesen Stand, mit Bias 0.

Die Schlüssel der ersten Schicht für einen Wert und sein Doppeltes: 0,001 gegen 0,002 Abstand 0,26, 0,1 gegen 0,2 noch 5,0e-4, 1 gegen 2 noch 4,9e-6, 3 gegen 6 7,2e-7, 389 gegen 778 genau 0. Auf dem Gitter von −3 bis 3 liegen alle positiven Werte ab 0,05 innerhalb 0,0026 voneinander. `depth_version` bis Minute 199, Form `median`: 1000 verschiedene Werte vom Band, 1000 verschiedene `float32`-Blicke, 75 verschiedene Schlüssel auf 6 Stellen. Beim Rohwert um 1,8e18 springen die Schlüssel ohne Ordnung (1,8e18 gegen 3,6e18 Abstand 1,16, wo 389 gegen 778 null ist). Dort ist die Norm numerisch nicht mehr sauber.

Das ist nicht die Skalenregel. Es heißt aber: die `float32`-Trennung, um die Schritt 9 und 10 gebaut sind, schützt eine Verschiedenheit, die die erste Schicht des Netzes bei Bias 0 fast ganz auf das Vorzeichen zurückführt. Ob ein trainierter Bias das öffnet, ist nicht gemessen.

### Schluss

Gebrochen. Die Depth-Uhr fällt ab Minute 182 in 28 von 100 Minutenschnitten auf den Rohwert, und der Blick legt dann fast jeden Stempel zusammen (bis 195: 397 323 auf 86). Der Rückfall in `parameters` ist dort die schlechteste der verfügbaren Wahlen. Die Latte von Schritt 10 sieht das nicht, weil sie auf vier Minuten wertet und flache Fits überspringt. Alles andere hält auf diesem Band: rund 120 000 Rückblicke ohne Kollision, Halteminuten 1620 von 1620, Gipfelverhältnis mindestens 0,451, Wähler und Kopie gleich. Keine Änderung an Regel oder Blick in diesem Durchgang. Eine Abnahme als optimale oder gleich laute Skala für alle Bestandteile gibt das nicht her.

### Abnahme

Der Bruch gilt. `_flat` gibt für die Depth-Uhr `affine, 0, 1, 1` zurück, also den Rohstempel. Auf dem Schnitt bis 195 werden daraus 86 `float32`-Werte aus 397 323 Stempeln. `span` auf demselben Schnitt legt 854 zusammen. Der Rückfall ist schlechter als jede Form, die er ersetzt.

Das ist kein Abschluss. Die Grenze `2^23` sagt, wann eine affine Skala nicht mehr jeden Schritt trennen muss. Sie sagt nicht, dass der Rohwert die richtige Wahl ist. Die Regel bleibt stehen, bis ein eigener Lauf den Rückfall durch die Form mit den wenigsten `float32`-Zusammenlegungen ersetzt und das wieder auf dem Band misst. Gleich laut für jeden Bestandteil ist das nicht. Der lauteste alte Druck bleibt 2089. Unter `span` ist der Körper nicht mehr MAD 1.

## Schritt 11

Vor dem Lauf. Zwei Wege, sonst dieselbe Regel.

Findet der Wähler eine Form, die auf dem Band in `float32` keinen Schritt zusammenlegt, bleibt es bei ihr. Findet er keine, fällt er nicht auf den Rohstempel. Er nimmt unter den Formen, die sich rechnen lassen, die mit den wenigsten benachbarten `float32`-Zusammenlegungen auf dem Band. Gleichstand: kleinerer Fit-Gipfel, dann der weitere Körper, dann die frühere Form. Eine flache Reihe bleibt `asinh`, sonst `log1p`, sonst roh.

Gezählt wird wie im Angriff: sortierte verschiedene Werte, Blick als `float32`, Differenz null.

Bestanden heißt: auf den Minutenschnitten 182 bis 197 geben beide Depth-Uhren nicht `affine, 0, 1, 1` zurück, und die Zahl der Zusammenlegungen ist das Minimum der neun Formen. Auf dem Schnitt bis 195 liegt sie unter der des Rohwerts. Die Fenster von Schritt 10, die eine saubere Form hatten, bleiben bei null Zusammenlegungen, Gipfelverhältnis mindestens 0,1, Halteminuten 1620 von 1620. Eine einzelne 10 und 20 bleiben verschieden. Cache von Schritt 6. Der Rückfall kommt erst in den Wähler, wenn diese Latte hält. Eine Restzahl an Zusammenlegungen ist dann keine saubere Trennung.

### Ergebnis Schritt 11

Lauf `schritt11.py`, Protokoll `schritt11.txt`. Die drei Blick-Tests bestanden. Der Rückfall steht danach im Wähler.

Kein Minutenschnitt der Depth-Uhren von 150 bis 199 gibt den Rohstempel zurück. Die Zahl ist überall das Minimum der neun Formen. Bis 182: `min`, Fit-Gipfel 4,14, 2189 von 377 951. Bis 195: `span`, Fit-Gipfel 2, 854 von 397 323. Bis 197: `min`, Fit-Gipfel 4,09, 3777 von 399 452. Die andere Uhr liegt daneben, 1996 bis 5097. Die 39 Fenster von Schritt 10 haben keinen solchen Rückfall, null Zusammenlegungen auf einer sauberen Form, Halteminuten 1620 von 1620, Gipfel nicht verfehlt.

Das erste Restpaar bis 195 hat die Lücke 999 936 ns und die Belastung 1,15e7, über `2^23`. Eine affine Skala trennt es in `float32` nicht. Die anderen Formen legen mehr zusammen. Die Restzahl ist diese Grenze, nicht eine übersehene der neun Formen.

## Schritt 12

Vor dem Lauf. Dieselbe Skala, nur die Breite. Die 854 Restpaare bis 195 werden als `float64` gezählt. Bestanden heißt: keines dieser benachbarten Paare fällt in `float64` zusammen. Der Wähler ändert sich nicht. Das sagt, ob die Restzahl eine Skalenlücke ist oder die Breite, in der `net.see` den Blick ablegt.

### Ergebnis Schritt 12

`schritt12.txt`. Dieselbe Skala, `span`, 397 323 Werte. In `float32` 854 benachbarte Paare zusammen, in `float64` null. Das erste Paar hat die Belastung 1,15e7. Die Restzahl ist die Breite von `float32`, nicht eine fehlende Form. `net.see` legt den Blick weiter als `float32` ab. Die erste Schicht mit Bias 0 bleibt, was Schritt 10 gemessen hat.

## Schritt 13

Vor dem Lauf. Keine neue Form.

`see` rechnet `embed * look(v)` mit `look.bias` 0, also `v` mal einen Vektor, und `LayerNorm` darüber. Für `v > 0` kürzt sich `v` heraus. Jede weitere Skala, die nur eine Zahl pro Druck liefert, kommt an derselben Stelle an. Eine Form kann die 854 Paare in `float32` nicht retten, und sie kann den Betrag an der ersten Schicht nicht retten.

Geprüft wird an einem frischen Netz, Saat 0, ohne `net.py` anzufassen. Drei Einspeisungen, nur im Skript nachgebaut: Malnehmen mit Bias 0, Malnehmen mit einem Bias ungleich 0, Addieren statt Malnehmen. Dazu die Tabelle auf dem Schnitt bis Minute 195, eine Zeile pro Reihe: Form, Zusammenlegungen in `float32` und in `float64`, Fit-Gipfel, Gipfel des Bandes, Körper-MAD, und wie viele verschiedene Schlüssel der ersten Schicht daraus werden.

Bestanden heißt noch keine Abgabe. Bestanden heißt: das Skript zeigt eine Einspeisung, bei der 10 und 20 verschiedene Schlüssel sind, der kleinste und der größte Blick von `depth_version` verschiedene Schlüssel sind, und die Tabelle keine stille Lücke hat. Die 854 Paare bleiben als Grenze von `float32` stehen, sofern die Einspeisung sie nicht aus der Breite holt. Flache Zahlen bleiben ungleich laut. Cache von Schritt 6. Nichts davon kommt in `scale.py`, `look.py` oder `net.py`, bevor die Zahlen da sind.

### Ergebnis Schritt 13

Lauf `schritt13.py`, Protokoll `schritt13.txt`. Frisches `Net`, Saat 0, Breite 32. `net.py` ist nicht angefasst. Der Nachbau von Malnehmen mit Bias 0 gibt auf acht Werten genau die Schlüssel von `net.see`. Nachgerechnet: `depth_ts_ns` bis 195 `span`, Skala 8,8288e10, 397 323 Stempel, 854 Zusammenlegungen in `float32`, 0 in `float64`, erstes Paar Lücke 999 936 ns, Belastung 1,152e7. Eine einzelne 10 und 20 bleiben verschieden. Lautester alter Druck auf den 39 Fenstern von Schritt 10: 2089, Minute 40, `ticker_hold_vol`, `median`.

Gleicher `embed`, gleiches `look.weight`, nur die Verbindung wechselt. Der Bias ungleich 0 ist der Vektor aus 32 Einsen. Abstand ist L2 der Schlüssel `k(norm1(·))` der ersten Schicht über alle Köpfe, Netz in `float32`. Die Norm eines Schlüssels liegt bei etwa 3.

| Fall | mal, Bias 0 | mal, Bias Einsen | addieren |
| --- | --- | --- | --- |
| Blick 10 gegen 20, Token `depth_version` | 5,2e-7 | 0,182 | 0,175 |
| Rohwert 10 gegen 20, flach, Blick 2,998 gegen 3,690 | 7,7e-7 | 0,195 | 0,195 |
| `depth_version` bis 199, Blick −389,16 gegen 2,00 | 5,89 | 5,75 | 6,48 |
| flach −1,9e-5 (`ticker_funding_rate`, bis 15) gegen 28,91 (`funding_next_settle_ms`, bis 195), eigene Token | 3,20 | 4,58 | 2,71 |
| dieselben zwei, ein Token | 2,63 | 4,04 | 2,69 |
| +1,9e-5 gegen 28,91, ein Token | 2,61 | 4,04 | 2,69 |
| erstes `float32`-Paar `depth_ts_ns`, Blick als `float32` | 0 | 0 | 0 |
| dasselbe Paar, Blick und Netz in `float64` | 7,1e-16 | 1,5e-9 | 2,3e-9 |

Malnehmen mit Bias 0 legt 10 und 20 zusammen. 5,2e-7 in `float32` ist Rundungsrauschen, in `float64` sind es 1,3e-7, das `eps` der `LayerNorm`. Die beiden anderen trennen um 0,18, relativ 0,056.

Der kleinste und der größte Blick von `depth_version` trennen alle drei, auch Bias 0, weil −389 und 2 verschiedene Vorzeichen haben. Der Fall unterscheidet die Einspeisungen nicht. 1,9e-5 gegen 28,9 trennen auch alle drei, weil 1,9e-5 in dem Band um 0 liegt, in dem `eps` die Norm hält.

Das Paar kommt als `float32` als ein Wert an, also überall 0. In `float64` trennen Bias Einsen und Addieren mit 1,5e-9 und 2,3e-9, Bias 0 mit 7e-16. Das liegt rund hundertmal unter der `float32`-Stufe eines Schlüssels vom Betrag 3. Die 854 Paare bleiben eine Grenze von `float32`, auch mit diesen Einspeisungen, solange das Netz in `float32` rechnet.

Zur Zählung: Der erste Lauf hat wie `angriff10_see` auf 6 Stellen gerundet und Bias 0 bei 10 gegen 20 als verschieden gezählt, weil 5e-7 Rauschen eine Rundungsgrenze kreuzt. In `float64` ist es auf 6 Stellen gleich. Im zweiten Lauf heißt verschieden: relativer Schlüsselabstand mindestens 1e-4. Die Messwerte sind dieselben.

Kandidaten: beide, Malnehmen mit Bias aus Einsen und Addieren. Nicht eingebaut. Keine weitere Einspeisung, keine neue Vermutung, weil keine der drei beide Paare verfehlt.

Was die Kandidaten nicht tun: Weit von 0 läuft der Schlüssel auch bei ihnen wie 1/v in die Richtung von `w`. Bei `depth_ts_ns` um |v| 130 geben 20 000 verschiedene `float32`-Blicke auf 6 Stellen 19 488 (Bias Einsen) und 19 718 (Addieren) Schlüssel. Bias 0 gibt 376.

Tabelle in `schritt13.txt`: 52 Reihen, keine ausgelassen, 7 flach mit |asinh| von 0 bis 28,91. Zusammenlegungen auf den sortierten verschiedenen Werten des Bandes (Abstand über 1e-8). Fit-Gipfel auf dem Fit, Band-Gipfel auf allem bis zur Linie. Körper zweimal: `body_gap` ist der Median der Nachbarlücke der verschiedenen Fit-Blicke, wie `_body`. `body_mad` ist die MAD der verschiedenen Fit-Blicke. Schlüssel: verschieden auf 6 Stellen, eigener Token, über bis zu 20 000 gleichmäßig gewählte verschiedene `float32`-Blicke des Bandes.

Die fünf schlechtesten Zeilen, nach `float32`-Zusammenlegungen, dann Band-Gipfel:

| Reihe | Form | `float32` | `float64` | Fit-Gipfel | Band-Gipfel | `body_gap` | `body_mad` | Schlüssel Bias 0 / Einsen / add |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `depth_cts_ns` | `least_span` | 1996 von 429 677 | 0 | 2 | 131,9 | 2,29e-5 | 0,945 | 465 / 19 789 / 19 767 von 20 000 |
| `depth_ts_ns` | `least_span` | 854 von 397 323 | 0 | 2 | 130,5 | 2,27e-5 | 0,906 | 376 / 19 488 / 19 718 von 20 000 |
| `ticker_hold_vol` | `mean` | 0 von 275 | 0 | 1,414 | 334,9 | 1,07 | 0,042 | 27 / 275 / 275 von 275 |
| `depth_version` | `median` | 0 von 6 948 060 | 0 | 2 | 246,4 | 3,56e-5 | 1 | 495 / 19 972 / 19 979 von 20 000 |
| `deal_cts_ns` | `span` | 0 von 1622 | 0 | 2 | 142,8 | 0,0991 | 0,811 | 98 / 1611 / 1606 von 1622 |

Keine Abgabe und nicht optimal. Die 854 und 1996 Paare der Depth-Uhren bleiben Grenzen von `float32`. Flache Zahlen bleiben ungleich laut. Der lauteste alte Druck bleibt 2089.

### Abnahme

Die Zahlen gelten. Malnehmen mit Bias 0 legt 10 und 20 auf einen Schlüssel. Malnehmen mit einem Bias aus Einsen und Addieren trennen sie um 0,18. Beides bleibt ein Kandidat im Skript, nichts davon steht in `net.py`.

Die 854 Paare kommen auch so nicht an. Als `float32` sind sie ein Wert. Als `float64` liegen die Schlüssel 2e-9 auseinander, unter der Stufe eines `float32`-Schlüssels. `depth_version` von −389 gegen 2 trennt schon Bias 0, weil das Vorzeichen wechselt. Das ist kein Beleg für den Betrag.

Keine Abgabe. Der offene Weg ist die Einspeisung, nicht eine weitere Form. Welche der beiden Kandidaten in den Blick kommt, ist ein eigener Lauf.

## Schritt 14

Vor dem Lauf. Zwei Kandidaten, ein frisches Netz, Saat 0. Malnehmen mit Bias 0 bleibt der Vergleich, nicht ein Kandidat.

Auf dem Schnitt bis Minute 195, jede der 52 Reihen, bis zu 2000 gleichmäßig gezogene verschiedene `float32`-Blicke. Eine Reihe hält einen Nachbarn, wenn der relative L2-Abstand der Schlüssel mindestens 1e-4 ist. Die Haltquote ist der Anteil dieser Nachbarn.

Gewonnen hat die höhere Median-Haltquote. Liegen die Mediane innerhalb 0,01, entscheidet `depth_ts_ns`. Liegt auch das innerhalb 0,01, gewinnt Malnehmen mit Bias Einsen, weil sich nur die Initialisierung ändert.

Bestanden heißt: der Sieger hat Median mindestens 0,95, `depth_ts_ns` mindestens 0,90, Blick 10 gegen 20 mindestens relativ 1e-3, und Blick 0,01 gegen 0,02 mindestens relativ 1e-3. Bias 0 liegt im Median darunter. Dann kommt nur der Sieger in `net.py`. Die 854 Paare bleiben eine `float32`-Grenze. Flache Zahlen bleiben ungleich laut.

### Ergebnis Schritt 14

Lauf `schritt14.py`, Protokoll `schritt14.txt`. Nicht bestanden. Nichts in `net.py`.

Median der Haltquote: Bias 0 ist 0,010, Bias Einsen 0,477, Addieren 0,478. `depth_ts_ns` liegt bei 0,153 und 0,170. 10 gegen 20 hält bei beiden Kandidaten (relativ 0,056 und 0,053), 0,01 gegen 0,02 auch (0,007 und 0,009). Der Sieger nach der Regel wäre Addieren. Die Latte 0,95 erreicht er nicht.

Ein `float32`-Schritt bei Betrag 130 ist etwa 1,5e-5. Ein relativer Schlüsselabstand von 1e-4 bei Norm 3 verlangt eine Lücke von 3e-4. Die Schwelle ist feiner als die Breite, in der der Blick dort überhaupt ankommt. Der Lauf sagt also nicht, dass die Einspeisungen die verschiedenen `float32`-Blicke auf einen Schlüssel legen.

## Schritt 15

Vor dem Lauf. Dieselben zwei Kandidaten, dieselbe Stichprobe. Zwei Schlüssel gelten als verschieden, wenn ihre `float32`-Werte verschieden sind. Das ist die Breite des Netzes.

Zusätzlich 500 aufeinanderfolgende verschiedene `float32`-Blicke von `depth_ts_ns` um den Median des Bandes. Das ist die dichte Stelle, nicht die ausgedünnte Stichprobe.

Bestanden heißt: Median der Stichprobe mindestens 0,95, `depth_ts_ns` in der Stichprobe mindestens 0,90, in den 500 dichten Blicken mindestens die Hälfte verschieden, 10 gegen 20 und 0,01 gegen 0,02 mindestens relativ 1e-3. Dann kommt der Sieger in `net.py`. Sonst nicht. Die 854 identischen `float32`-Blicke bleiben draußen, sie sind schon ein Wert.

### Ergebnis Schritt 15

Lauf `schritt15.py`, Protokoll `schritt15.txt`. Nicht bestanden. Nichts in `net.py`.

Zwei `float32`-Schlüssel gelten schon als verschieden, wenn ein Bit kippt. Das tut auch das Rauschen von Bias 0. Median 1,0 für alle drei, auch in 500 dichten Blicken von `depth_ts_ns` um −59, Stufe dort 3,8e-6. 10 gegen 20 bleibt bei Bias 0 relativ 1,6e-7. Die Regel verlangt, dass Bias 0 schlechter liegt. Tut er in dieser Zählung nicht. Die Zählung sieht den Unterschied nicht, den Schritt 14 gesehen hat.

## Schritt 16

Vor dem Lauf. Keine neue Schwelle als Halt oder nicht. Gemessen wird der Median des relativen Nachbarabstands, auf denselben 2000 Blicken und auf den 500 dichten Blicken von `depth_ts_ns`, für alle drei Einspeisungen. Dazu `deal` und `ticker_high_24`, die in Schritt 14 unter 1e-4 geblieben sind.

Bestanden heißt: beim Sieger ist der dichte Median mindestens zehnmal der von Bias 0 und mindestens 1e-4, und 10 gegen 20 bleibt mindestens relativ 1e-3. Dann kommt er in `net.py`. Liegt der dichte Median darunter, ist das die Grenze: ein `float32`-Schritt der Uhr kommt im Schlüssel nicht in dieser Größe an. Dann wird nichts eingebaut.

### Ergebnis Schritt 16

Lauf `schritt16.py`, Protokoll `schritt16.txt`. Nicht bestanden. Nichts in `net.py`.

Auf 500 aufeinanderfolgenden `float32`-Blicken von `depth_ts_ns` um −59, Stufe 3,8e-6: Median des relativen Schlüsselabstands 1,20e-7 bei Bias 0, 1,32e-7 bei Bias Einsen, 1,16e-7 beim Addieren. Die Kandidaten sind dort nicht besser als Bias 0. 10 gegen 20 bleibt bei ihnen relativ 0,056 und 0,053.

Die ausgedünnten 2000 Punkte liegen bei Bias Einsen auf 1,4e-5, hundertmal über Bias 0. Das sind nicht die Nachbarn. `ticker_high_24`, 59 Werte, bleibt bei 1,6e-6.

Ein `float32`-Schritt bei Betrag 59 ändert den Schlüssel nur im `eps` der `LayerNorm`, bei allen drei Einspeisungen. Damit ein solcher Schritt relativ 1e-4 auf einem Schlüssel der Norm 3 wird, müsste der Betrag nach der Norm mit etwa 80 malgenommen werden. Dann erdrückt ein Blick von 130 den Token. Das ist nicht eingebaut.

## Schritt 17

Vor dem Lauf. Eine Zahl in `float32` ist für diese Uhr fertig. `|x - Mitte| / Lücke` über `2^23` lässt keinen affinen Blick jeden Schritt trennen, und bei Betrag 59 liegt ein Schritt im `eps` der Norm. Zwei Zahlen können das, eine nicht.

Für eine Reihe, deren Belastung über `2^22` liegt: Mitte ist der Median der verschiedenen Fit-Werte. Die Weite `W` ist `2^22` mal die kleinste Lücke der verschiedenen Fit-Werte, mindestens 1. Fein ist `(x - Mitte)` gefaltet in `[-W/2, W/2)`, geteilt durch `W/4`, also Fit-Betrag höchstens 2 innerhalb eines Fensters. Grob ist der ganzzahlige Fensterindex, geteilt durch seine eigene Spanne auf dem Band, sodass sein Betrag höchstens 2 ist. Beide bleiben umkehrbar aus den gespeicherten `Mitte` und `W`.

Eingespeist wird wie der Kandidat aus Schritt 13, Malnehmen mit Bias aus Einsen, zwei Werte, derselbe Token: `embed * look(fein) + embed * look(grob)`. Frisches Netz, Saat 0. Nichts in `net.py`.

Bestanden auf `depth_ts_ns` bis Minute 195 heißt: benachbarte Stempel mit Lücke unter 2 ms sind im Fein-Kanal in `float32` verschieden, ihr relativer Schlüsselabstand ist mindestens 1e-3, und zwei Token beim selben Fein-Wert bleiben mindestens relativ 1e-3 auseinander. 10 gegen 20 auf einer eigenen Reihe bleibt mindestens relativ 1e-3. Die 854 Paare, die in einem Kanal schon ein `float32`-Wert wären, dürfen hier nicht mehr eines sein. Flache Reihen bleiben eine Zahl. Cache von Schritt 6.

### Ergebnis Schritt 17

Lauf `schritt17.py`, Protokoll `schritt17.txt`. Nicht bestanden. Nichts in `net.py`.

Schnitt bis Minute 195, Fit 190..194, Band ab Minute 0. Beide Depth-Uhren haben die kleinste Fit-Lücke 999 936 ns, also `W` = 4,194e12 ns, 69,9 Minuten. Belastung `max |x − Mitte|` durch die kleinste Lücke: 1,152e7, das 2,75-Fache von `2^22`, also zwei Kanäle. Das Band liegt in den Fenstern −3 bis 0, Spanne 3, grob ist −1, −2/3, −1/3 oder 0. Fein füllt auf dem Band [−2, 2), auf dem Fit nur bis 0,17. Der Nachbau mit einem Kanal gibt genau die Schlüssel von `schritt13` Malnehmen mit Bias Einsen.

Rückbau aus `Mitte`, `W`, Spanne, fein und grob: aus `float64` exakt, aus `float32` legal für alle 397 323 und 429 677 Werte. Größter Fehler 62 460 ns, relativ 3,5e-14, unter einer halben Lücke, die zurückgebauten Werte bleiben benachbart verschieden. Die Spanne gehört zu den gespeicherten Zahlen, ohne sie kommt der Index aus grob nicht zurück.

| | `depth_ts_ns` | `depth_cts_ns` |
| --- | --- | --- |
| benachbarte Paare unter 2 ms | 186 342 | 225 253 |
| davon fein in `float32` verschieden | 186 342 | 225 253 |
| davon `float32`-Schlüssel gleich | 0 | 0 |
| relativer Schlüsselabstand Min / Median / Max | 1,35e-7 / 5,69e-7 / 1,50e-6 | 1,32e-7 / 3,85e-7 / 9,33e-7 |
| davon mindestens 1e-3 | 0 | 0 |
| zum Vergleich ein Kanal, installierter Blick, Median | 1,29e-7 | 1,11e-7 |
| alte `float32`-Paare: zwei Eingaben / zwei Schlüssel | 854 / 854 | 1996 / 1996 |
| gleicher Fein-Wert, anderes Fenster, Min | 0,052 | 0,055 |

10 gegen 20, Token `depth_version`: ein Kanal 0,056, Summe der zwei Blicke mit grob 0 0,108. `depth_ts_ns` gegen `depth_cts_ns` beim selben fein und grob: mindestens 1,5.

Gefallen ist nur der Nachbarabstand. Eine Lücke von 1 ms ist im Fein-Kanal `4 / 2^22` = 9,5e-7, das sind mindestens acht `float32`-Stufen. Darum bleiben alle Paare verschieden, auch die 854 und 1996, und auch ihre Schlüssel. Im Schlüssel kommt davon relativ 0,14 bis 0,53 (Min, Median) pro Fein-Einheit an. Für 1e-3 im ungünstigsten Paar braucht eine Lücke mindestens 7e-3 Fein-Einheiten. Das ist nicht mehr das `eps` aus Schritt 16, sondern die Weite: `W = 2^22 · Lücke` legt eine Lücke mit Absicht nahe an die Stufe von `float32`.

Nicht in der Latte, aber gemessen: Beide Blicke teilen Gewicht und Bias, also ist die Summe `embed · ((fein + grob) · w + 2)`. Der Schlüssel sieht nur `fein + grob`. Zwei Stempel aus verschiedenen Fenstern mit gleicher Summe liegen relativ 2,7e-8 bis 2,5e-7 auseinander, das ist Rauschen. Auf diesem Band trifft das keinen Stempel: 397 323 und 429 677 verschiedene `float32`-Schlüssel. Das ist die Dichte des Bandes, nicht die Kodierung.

`deal_ts_ns` liegt im Cache, nicht in der Latte. Belastung mit der kleinsten Band-Lücke 1,153e7, also zwei Kanäle. Mit der kleinsten Fit-Lücke, 3,0e7 ns, wären es 3,8e5, also eine Zahl. `W` aus der Fit-Lücke ist 1,258e14 ns, 2097 Minuten, das ganze Band liegt in Fenster 0. Die 17 Paare unter 2 ms sind fein verschieden, relativ 3,3e-8 bis 1,5e-7. Rückbau legal, 1622 von 1622.

Flache Reihen bleiben eine Zahl, nicht berührt. Keine Abgabe.

### Vor dem zweiten Lauf

Nur `W` ändert sich: `2^8` mal die kleinste Fit-Lücke statt `2^22`, bei den Depth-Uhren 0,256 s. Mitte, Faltung, grob durch die Spanne, Einspeisung vor der `LayerNorm` und die Latte bleiben. Eine Lücke von 1 ms ist dann `2^-6` = 0,0156 Fein-Einheiten. Bei 0,138 pro Fein-Einheit im ungünstigsten Paar des ersten Laufs sind das etwa 2e-3.

Erwartet, vor dem Lauf: Das Band füllt dann rund 45 700 Fenster. Ein Fenster weiter ist grob um 1/45 700 = 2,2e-5 verschoben. Gleicher Fein-Wert in Nachbarfenstern liegt dann im Schlüssel um Größenordnung 1e-5 auseinander, unter 1e-3. Mit grob durch die Spanne ist Fein-Schritt mal Grob-Schritt `4 · Lücke / Bandbreite` = 3,4e-7, für jedes `W`. Beide über 7e-3 geht nicht. Fällt die Latte dort, kann eine Weite allein beides nicht, solange grob durch die Spanne geteilt wird und beide Blicke dasselbe Gewicht haben. Bei vielen Fenstern werden alle benachbarten Fensterpaare des Bandes gemessen und das erste gegen das letzte. Nachbarn haben den kleinsten Grob-Abstand.

### Ergebnis, zweiter Lauf

`schritt17.py --run 2`, Protokoll `schritt17-zweiter.txt`. Nicht bestanden, an der vorhergesagten Stelle. Nichts in `net.py`. Kein dritter Lauf.

`W` = 2,56e8 ns. Fenster −45 011 bis 690 bei `depth_ts_ns`, −45 018 bis 683 bei `depth_cts_ns`, Spanne 45 701, davon 22 638 und 22 698 belegt. Rückbau aus `float32` und `float64` legal und exakt, Fehler 0 ns, bei allen 397 323 und 429 677 Werten.

| | `depth_ts_ns` | `depth_cts_ns` |
| --- | --- | --- |
| Paare unter 2 ms, fein verschieden | 186 342 von 186 342 | 225 253 von 225 253 |
| davon über eine Fenstergrenze | 907 | 987 |
| relativer Schlüsselabstand Min / Median | 2,27e-3 / 8,67e-3 | 2,44e-3 / 5,80e-3 |
| davon mindestens 1e-3 | 186 342 | 225 253 |
| alte `float32`-Paare, Min | 2,28e-3, 854 von 854 | 2,46e-3, 1996 von 1996 |
| gleicher Fein-Wert, Nachbarfenster, Min / Median | 3,1e-6 / 1,3e-5 | 3,3e-6 / 8,7e-6 |
| davon mindestens 1e-3 | 91 von 928 158 | 71 von 930 618 |

Der Nachbarabstand hält jetzt, mit 0,146 und 0,156 pro Fein-Einheit wie im ersten Lauf. Gefallen ist grob: ein Fenster weiter ist 1/45 701, im Schlüssel 3e-6 bis 1e-5. Fein-Schritt mal Grob-Schritt bleibt 3,4e-7. Eine Weite allein trennt nicht beides, solange grob durch die Spanne geteilt wird. Das geteilte Gewicht ist dafür nicht die Ursache: ein Grob-Schritt von 2,2e-5 bleibt auch mit eigenem Gewicht ein Schritt von 2,2e-5. Das geteilte Gewicht macht die Zusammenlegung unten.

Die Summe `fein + grob` legt jetzt Schlüssel genau zusammen: auf dem Gitter gleiche Summe in Nachbarfenstern, Min 0, Median 1,3e-7. Das wären Stempel rund 0,256 s auseinander. Auf diesem Band trifft es keinen: 397 323 und 429 677 verschiedene `float32`-Schlüssel. 10 gegen 20 bleibt 0,056 und 0,108. `deal_ts_ns`, nicht in der Latte: `W` aus der Fit-Lücke 7,68e9 ns, 17 Paare unter 2 ms bei 8,8e-5 bis 4,1e-4, Rückbau legal.

Offen, nicht gelaufen: grob nicht durch die Spanne teilen, und die zwei Blicke getrennt halten. Das ist ein eigener Schritt mit eigener Vermutung. Flache Reihen bleiben eine Zahl. Keine Abgabe.

## Schritt 18

Vor dem Lauf. Grob wird nicht durch die Spanne geteilt. `W` bleibt `2^8` mal die kleinste Fit-Lücke. Fein bleibt die Faltung in `[-W/2, W/2)`, geteilt durch `W/4`.

Der Fensterindex `i` geht nicht als eine große Zahl in den Blick. Er wird in Stücke zu 64 zerlegt. `mid = ((i mod 64) - 32) / 16`, Betrag höchstens 2. Die nächste Stufe ebenso, bis die letzte Stufe betragsmäßig unter 32 liegt. Jede Stufe hat einen eigenen Blick-Vektor, nicht dasselbe Gewicht. Summe `embed * look_k(v_k)` mit Bias aus Einsen, vor der `LayerNorm`. Frisches Netz, Saat 0.

Bestanden auf beiden Depth-Uhren bis Minute 195: jedes Paar unter 2 ms hat relativen Schlüsselabstand mindestens 1e-3, derselbe Fein-Wert im Nachbarfenster auch, zwei Token bei gleichen Kanalwerten mindestens 1e-3, 10 gegen 20 mindestens 1e-3, Rückbau legal. Die alten 854 und 1996 Paare sind dabei. Nichts in `net.py`, solange das nicht hält. Flache Reihen bleiben eine Zahl.

### Ergebnis Schritt 18

Lauf `schritt18.py`, Protokoll `schritt18.txt`. Bestanden, im ersten Lauf. Kein zweiter Lauf. Nichts in `net.py`.

Schnitt bis Minute 195, Fit 190..194, Band ab Minute 0. `W` = 2,56e8 ns. Fensterindex −45 011 bis 690 und −45 018 bis 683. Zwei Stufen reichen, oben bleibt −11 bis 0. Vier Kanäle: fein, `mid_0`, `mid_1`, oben, jeder mit Betrag höchstens 2. Blick-Vektor von fein ist `net.look.weight` des frischen Netzes, Saat 0, die anderen drei `randn` aus `torch.Generator` mit Saat 1, 2, 3. Bias Einsen. Mit einem Kanal gibt der Nachbau genau die Schlüssel von `schritt13`.

Rückbau aus `Mitte`, `W` und den vier Kanälen, aus `float64` und aus `float32`: legal und exakt, Fehler 0 ns, bei allen 397 323 und 429 677 Werten. Die Spanne wird nicht mehr gebraucht.

| | `depth_ts_ns` | `depth_cts_ns` |
| --- | --- | --- |
| Paare unter 2 ms, alle, nicht nur Nachbarn | 213 499 | 267 394 |
| davon zwei Stempel dazwischen nicht benachbart | 27 157 | 42 141 |
| davon über eine Fenstergrenze | 1118 | 1288 |
| relativer Schlüsselabstand Min / Median | 2,15e-3 / 5,51e-3 | 1,87e-3 / 3,48e-3 |
| davon mindestens 1e-3 | alle | alle |
| alte `float32`-Paare darin / Min | 854 von 854 / 2,26e-3 | 1996 von 1996 / 2,07e-3 |
| gleicher Fein-Wert, Nachbarfenster `i` gegen `i+1`, jedes `i`, 41 Fein-Werte, Min / Median | 5,9e-3 / 1,27e-2 | 5,5e-3 / 1,31e-2 |
| dasselbe, nur mit Übertrag in `mid_1`, Min | 0,54 | 0,67 |
| verschiedene `float32`-Schlüssel auf dem Band | 397 323 von 397 323 | 429 677 von 429 677 |

Zwei Token bei gleichen Kanalwerten, je 4000 Stempel: `depth_ts_ns` gegen `depth_cts_ns` und umgekehrt mindestens 1,49, gegen `depth_version` mindestens 1,39. 10 gegen 20, ein Kanal: 0,056.

Die knappste Zahl ist `depth_cts_ns` unter 2 ms, 1,87e-3, das 1,9-Fache der Latte. Ein Nachbarfenster trennt, weil `mid_0` um 1/16 springt, nicht um 1/45 701 wie in Schritt 17. Ein eigener Blick-Vektor pro Kanal nimmt die Zusammenlegung `fein + grob` aus Schritt 17 weg. Gezählt sind dabei die Schlüssel des Bandes, nicht jedes denkbare Paar.

`deal_ts_ns`, nicht in der Latte: `W` aus der Fit-Lücke 3,0e7 ns ist 7,68e9 ns. Die 17 Paare unter 2 ms liegen bei 1,0e-4 bis 2,9e-4, unter 1e-3. Eine Lücke von 1 ms ist dort 5,2e-4 Fein-Einheiten, weil die Fit-Lücke 30 ms ist. Rückbau legal, 1622 von 1622.

Was das nicht ist: ein Schnitt, ein ungelerntes Netz, nur die Schlüssel der ersten Schicht. `Mitte` und `W` kommen aus dem Fit und wandern mit jedem Fenster. Die Zahl der Stufen hängt davon ab, wie weit das Band zurückreicht. Ein festes Netz braucht eine feste Kanalzahl. `see` nimmt heute eine Zahl pro Druck. Keine Abgabe, nicht optimal. Flache Reihen bleiben eine Zahl.

### Abnahme

Die Zahlen des ersten Laufs gelten. Beide Depth-Uhren halten die Latte, engste Stelle `depth_cts_ns` 1,87e-3. Rückbau 0 ns. Das ist ein Kandidat für diese beiden Uhren auf diesem Schnitt, keine Abgabe. `deal_ts_ns` verfehlt 1e-3, weil `W` aus seiner Fit-Lücke von 30 ms kommt und 1 ms darin klein ist. Die Kanalzahl hängt am Band. `see` nimmt weiter eine Zahl.

## Schritt 19

Vor dem Lauf. `W` ist für jede Uhr `2^8` mal 1 ms, also 0,256 s, nicht die Fit-Lücke. Dieselbe Zerlegung in 64, vier Kanäle, fehlende Stufen sind 0. Eigene Gewichte, Saat wie in Schritt 18.

Bestanden heißt: `depth_ts_ns`, `depth_cts_ns`, `deal_ts_ns` und `deal_cts_ns` bis Minute 195, jedes Paar unter 2 ms mindestens relativ 1e-3, Nachbarfenster auch, zwei Token mindestens 1e-3, 10 gegen 20 mindestens 1e-3, Rückbau legal. Sonst nicht einbauen.

### Ergebnis Schritt 19

Lauf `schritt19.py`, Protokoll `schritt19.txt`. Bestanden, im ersten Lauf. Kein zweiter Lauf, keine Basis 16. Nichts in `net.py`.

`W` = 256 000 000 ns für alle vier Uhren. `Mitte` bleibt der Median der verschiedenen Fit-Werte. Fensterindex −45 008 bis 690, −45 016 bis 682, und −45 038 bis 631 bei beiden Deal-Uhren. Alle vier brauchen zwei Stufen, also fein, `mid_0`, `mid_1`, oben. Keine Stufe fehlt, keine Null aufgefüllt. Saat wie in Schritt 18, Bias Einsen, Einspeisung vor der `LayerNorm`.

Fein hat auf jedem Band 256 oder 254 verschiedene `float32`-Werte. Die Stempel liegen auf einem Millisekunden-Raster, `W/4` ist 64 ms, also ist fein hier die Millisekunde im Fenster. Rückbau aus `Mitte`, `W` und vier Kanälen, aus `float64` und `float32`: legal und exakt, 0 ns, bei 397 323, 429 677, 1622 und 1622 Werten.

| | `depth_ts_ns` | `depth_cts_ns` | `deal_ts_ns` | `deal_cts_ns` |
| --- | --- | --- | --- | --- |
| Paare unter 2 ms | 213 499 | 267 394 | 17 | 17 |
| relativer Schlüsselabstand Min / Median | 2,15e-3 / 5,51e-3 | 1,87e-3 / 3,47e-3 | 2,50e-3 / 3,11e-3 | 1,93e-3 / 2,61e-3 |
| alte `float32`-Paare darin, Min | 854 von 854, 2,15e-3 | 1996 von 1996, 2,02e-3 | 0 | 0 |
| Nachbarfenster `i` gegen `i+1`, jedes `i`, 41 Fein-Werte, Min / Median | 5,9e-3 / 1,27e-2 | 5,5e-3 / 1,31e-2 | 4,4e-3 / 8,3e-3 | 6,8e-3 / 1,16e-2 |
| Nachbarfenster mit Übertrag, Min | 0,54 | 0,67 | 0,38 | 0,55 |
| verschiedene `float32`-Schlüssel auf dem Band | alle | alle | alle | alle |

Zwei Token bei gleichen Kanalwerten: Depth gegen Depth mindestens 1,50, `depth_ts_ns` gegen `depth_version` 1,42, `deal_ts_ns` gegen `deal_cts_ns` 1,23, `deal_cts_ns` gegen `depth_cts_ns` 1,16. 10 gegen 20, ein Kanal: 0,056.

Die Depth-Zahlen sind fast die aus Schritt 18, weil 1 ms und die Fit-Lücke 999 936 ns dort fast gleich sind. Die Deal-Uhren halten jetzt: 1 ms ist 0,0156 Fein-Einheiten statt 5,2e-4. Knappste Stelle bleibt `depth_cts_ns` unter 2 ms, 1,87e-3, dann `deal_cts_ns` mit 1,93e-3. Unter 2 ms gibt es bei Deal nur 17 Paare.

`deal_ts_ns` und `deal_cts_ns` sind im Cache dieselben 2024 Drucke bis Minute 195. Die Deal-Spalten der Tabelle unterscheiden sich nur durch den Token. Das ist eine Uhr, zweimal gemessen.

Was das nicht ist: ein Schnitt, ein ungelerntes Netz, nur die Schlüssel der ersten Schicht. `W` liegt jetzt fest, `Mitte` wandert weiter mit dem Fit. Vier Kanäle reichen, solange der Fensterindex unter 32 · 64² = 131 072 bleibt, das sind rund 9,3 Stunden um die Mitte. `see` nimmt weiter eine Zahl pro Druck. Keine Abgabe, nicht optimal. Flache Reihen bleiben eine Zahl.

### Abnahme

Die vier Uhren halten die Latte auf diesem Schnitt. Engste Stelle 1,87e-3. Rückbau 0 ns. Das ist der Kandidat für Uhren, nicht die Abgabe. `see` nimmt eine Zahl. Vier Kanäle reichen 9,3 Stunden. Flache Reihen und der alte Druck bei 2089 sind unberührt.

## Schritt 20

Vor dem Lauf. Die Summe aus Schritt 19 ist nicht `see`. `see` gibt jedem Druck einen eigenen Schlüssel. Vier Kanäle sind vier Drucke mit vier Token und einem gemeinsamen `look`, Bias aus Einsen. `hidden = embed_k * (v * w + 1)`, dann `LayerNorm` und `k`.

Eine Millisekunde ist immer `1e6 / (W/4) = 0,015625` im Fein-Kanal, auf jedem Schnitt. Gemessen wird das Minimum des relativen Schlüsselabstands auf dem ganzen Fein-Gitter in `[-2, 2)`. Ein Fensterschritt ist `1/16` im ersten Index-Stück, dasselbe auf diesem Gitter. 10 gegen 20 bleibt ein Kanal. Der Rückbau bis Minute 195 bleibt der aus Schritt 19.

Bestanden heißt: Fein-Minimum und Index-Minimum mindestens 1e-3, 10 gegen 20 mindestens 1e-3. Dann kann `see` die Kanäle als eigene Drucke tragen. Darunter nicht einbauen. Flache Reihen bleiben eine Zahl.

Ergebnis, `schritt20.txt`. Fein-Schritt 0,015625, Minimum 0,00217 auf 255 Gitterpunkten. Index-Schritt 1/16, Minimum 0,0125 auf 64 Punkten. 10 gegen 20: 0,056. Rückbau der vier Uhren bis Minute 195: 0 ns, alle Werte legal. Bestanden.

Eingebaut. Eine Uhr ist vier Drucke, Token am Ende des Vokabulars, ein gemeinsames `look`, Bias aus Einsen. Fensterbreite fest 0,256 s, immer zwei Index-Stellen. Andere Reihen bleiben eine Zahl. Die drei Blick-Tests laufen. Das ist nicht die Abgabe: die Tabelle über alle Reihen fehlt, flache Werte und der alte Druck bei 2089 stehen, die Mitte wird jedes Fenster neu gesetzt, vier Kanäle reichen etwa 9,3 Stunden.

## Schritt 21

Vor dem Lauf. Eine Zeile pro Reihe auf dem Schnitt bis Minute 195, mit dem eingebauten Code. Eine bewegte Reihe ohne Uhr gilt nur, wenn benachbarte verschiedene Werte in `float32` getrennt bleiben, der Gipfel auf dem Fit zwischen 0,5 und 4 liegt, der Gipfel auf dem Vorspann höchstens das Zehnfache ist, und die MAD der verschiedenen Fit-Werte mindestens 0,1 ist. Eine Uhr gilt nur, wenn zwei verschiedene Stempel vier verschiedene `float32`-Kanäle haben und jeder Kanal höchstens 2 ist. Eine flache Reihe gilt nur, wenn nicht jede Stufe auf 1 liegt. Darunter ist die Zeile kein Abgabe-Kandidat. Die Tabelle ist die Messung, nicht die Abgabe.

Ergebnis, `schritt21.txt`. 9 von 52 Zeilen fallen. Uhren: 0 Zusammenlegungen, Kanal höchstens 2. Die Spalte `keys` der Uhren zählt nur den Fein-Kanal, 256 Stufen, nicht den Stempel. Die vier Kanäle zusammen bleiben verschieden.

Gefallen: `deal_size` (Vorspann 61 bei Fit 2, MAD 0,096), `depth_ask` (MAD 0,069), `depth_ask_size` (0,049), `depth_bid` (0,013), `depth_bid_size` (0,051), `depth_version` (Vorspann 246 bei Fit 2), `funding` (87), `ticker_funding_rate` (87), `ticker_hold_vol` (335, MAD 0,042). Flach und laut bleibt stehen: `funding_next_settle_ms` 28,9, `ticker_high_24` 11,5. Die Latte hat sie durchgelassen, weil sie nicht auf 1 liegen.

## Schritt 22

Vor dem Lauf. Dieselbe Latte, dieselben neun Reihen, jede schon legale Form aus dem Picker, nicht nur der Sieger. Eine Form zählt, wenn sie auf Fit und Vorspann in `float32` trennt, der Fit-Gipfel zwischen 0,5 und 4 liegt, der Vorspann höchstens das Zehnfache ist, und die MAD der verschiedenen Fit-Werte mindestens 0,1 ist. Gibt es für eine Reihe keine solche Form, bleibt der Sieger. Nichts wird eingebaut, nur gezählt.

Der erste Lauf von `schritt22.py` hat Blick und Werte in verschiedener Länge verglichen. Der ist verworfen. Der zweite Lauf steht in `schritt22.txt`.

Ergebnis. 8 von 9 Reihen haben mindestens `asinh2_median` innerhalb der Latte, `float32` getrennt, Fit-Gipfel zwischen 0,5 und 4, Vorspann darunter das Zehnfache, MAD mindestens 0,1. `funding` und `ticker_funding_rate` auch mit `asinh_median` und `asinh_mean`. `ticker_hold_vol` auch mit `asinh_median`. `depth_version` hat keine Form: wer trennt, lässt den Vorspann bei 244 bis 246; wer den Gipfel unter 10 drückt, legt Millionen Werte in `float32` zusammen. Nicht eingebaut.

Die MAD von 1 ist die Einheit der Form. Der benachbarte Schritt im Buch bleibt bei etwa 0,001. Die Latte sagt nichts darüber, ob der Schritt im Schlüssel ankommt.

## Schritt 23

Vor dem Lauf. `depth_bid`, `depth_ask`, `depth_bid_size`, `depth_ask_size` auf dem Fit bis Minute 195, Form `asinh2_median`. 2000 aufeinanderfolgende verschiedene `float32`-Blicke aus der Mitte. Frisches Netz, Seed 0, Bias Einsen, ein `look`. Der kleinste relative Schlüsselabstand muss mindestens 1e-3 sein. Dieselbe Zählung für `span`, nur als Vergleich. Darunter wird `asinh2_median` nicht eingebaut. `depth_version` bleibt offen.

Ergebnis, `schritt23.txt`. Nicht bestanden. `asinh2_median`, kleinster relativer Schlüsselabstand: `depth_bid` 1,26e-5, `depth_ask` 5,5e-6, Größen 1,8e-5 und 4,2e-5. Der Median liegt bei 2e-4 bis 7e-4. `span` ist leiser. Nicht eingebaut.

## Schritt 24

Vor dem Lauf. Dieselbe Fensterzerlegung wie bei der Uhr, für `depth_bid`, `depth_ask` und die beiden Größen. `W = 256` mal die kleinste positive Lücke im Fit. Ein Schritt dieser Lücke ist dann 0,015625 im Fein-Kanal, und der Schlüsselabstand ist der aus Schritt 20, Minimum 0,00217. Neu gemessen wird nur die Spanne des Fensterindex auf Fit und Vorspann, der Rückbau, und ob vier Kanäle reichen (`|Index| < 32 * 64^2`). `depth_version` nur mit Lücke und Spanne, nicht als bestanden erklärt. Nichts einbauen.

Ergebnis, `schritt24.txt`. Alle fünf passen in vier Kanäle. Rückbau 0, jede Stufe legal. `depth_bid` und `depth_ask`: Lücke 0,1, eine Index-Stelle, Band bis 766 Fenster. Die Größen: Lücke 1, eine Stelle. `depth_version`: Lücke 1, zwei Stellen, Index bis 27054, unter 131072. Ein Schritt der Lücke ist 0,015625 im Fein-Kanal. Der Schlüsselabstand dazu ist der aus Schritt 20, Minimum 0,00217. Nicht eingebaut.

## Schritt 25

Die fünf Reihen aus Schritt 24 gehen denselben Weg wie die Uhr. Vier Drucke, Token am Ende, Breite `256` mal die kleinste Lücke im Fit. Eine flache Reihe ohne Lücke bleibt eine Zahl. Die Blick-Tests laufen. `ticker_hold_vol`, `deal_size`, `funding` und die flachen Lagen sind nicht in dieser Form. Die Tabelle aus Schritt 21 gilt für die fünf nicht mehr.

## Gelesen vor Schritt 26

Keine dieser Arbeiten ist auf diesem Band gemessen. Was folgt, ist je ein Satz, was sie für die offenen Reihen heißt, nicht ein Ergebnis. RevIN, der Vergleich der Fenster-Normen, mask-aware mit `asinh`, R²-IN, NoRIN und SAN sind schon gelesen und hier nicht neu.

1. Golkar et al., „xVal: A Continuous Numerical Tokenization for Scientific Language Models“, 2023, https://arxiv.org/abs/2310.02989. Embedding mal Wert, dann `LayerNorm`, also die Bauart von `see`. Die Autoren schreiben selbst, dass die Norm den Wert wie `x / sqrt(1 + x²)` drückt und der Bereich darum eng ist; sie normieren auf [−5, 5]. Mit `k > 0` nehmen sie mehrere Vektoren `tanh(x · 10^i)`, eine Größenordnung pro Vektor. Für uns: eine flache Stufe von 29 liegt in der Sättigung, eine von 0,003 nahe am Schlüssel für 0. In dieser Bauart sind die zwei nicht gleich laut, und das ist keine Eigenheit unseres Netzes.
2. Zhou, Fu, Soltanolkotabi, Jia, Sharan, „FoNE: Precise Single-Token Number Embeddings via Fourier Features“, 2025, ICLR 2026, https://arxiv.org/abs/2502.09741. Pro Stelle ein Paar `cos, sin` mit Periode `10^i`. Sie begründen alle Skalen damit, dass ein großes `T` allein Nachbarn nicht trennt. Für uns: dasselbe Argument wie die Stellen zur Basis 64. Für `ticker_hold_vol` und `deal_size` heißt es, der kleinste Schritt braucht einen eigenen Kanal und der Schwanz eigene grobe Stellen. Unsere Stellen sind gefaltet und linear, nicht periodisch; ob periodisch besser trennt, ist hier nicht gemessen.
3. Ansari et al., „Chronos: Learning the Language of Time Series“, 2024, https://arxiv.org/abs/2403.07815. Mittel-Skalierung, dann 4094 gleiche Fächer in [−15, 15]. Die Autoren nennen zwei Grenzen selbst: Überlauf, wenn die Skala klein gegen die Spitzen ist, und Verlust der Auflösung bei großem Betrag und kleiner Streuung. Für uns: das sind genau `deal_size` (Vorspann 61 bei Fit 2) und `ticker_hold_vol` (Betrag 1,7e6, Schritt 7). Gleiche Fächer lösen keinen der beiden Fälle.
4. Cohen et al. (Datadog), „This Time is Different: An Observability Perspective on Time Series Foundation Models“ (Toto), 2025, NeurIPS 2025, https://arxiv.org/abs/2505.14766. Kausale Instanz-Norm pro Fenster aus der Vergangenheit, Mindest-Streuung 0,1, und eine Klammer aus der Statistik der ganzen Reihe, weil rein kausal instabil war. Für uns: eine Mitte, die mit jeder Zeile neu gesetzt wird, ist dort der Normalfall, und ein Fit aus dem Rückblick kennt den Vorspann nicht. Die Klammer über die ganze Reihe bricht die Kausalität, die übernehmen wir nicht. Dass derselbe Rohwert nach einem Refit andere Kanäle hat, ist also erwartet.
5. Hafner, Pasukonis, Ba, Lillicrap, „Mastering Diverse Domains through World Models“ (DreamerV3), 2023, Nature 2025, https://arxiv.org/abs/2301.04104. `symlog` auf Vektor-Eingaben, damit die Größenordnung egal ist. Für uns: das ist `asinh` ohne Mitte. Es drückt den Gipfel von `funding` und `ticker_hold_vol`, aber ein Schritt bei großem Betrag wird um etwa `1/|x|` kleiner. Das ist der Bruch aus Schritt 23, nicht eine Lösung dafür.
6. Gorishniy, Rubachev, Babenko, „On Embeddings for Numerical Features in Tabular Deep Learning“, NeurIPS 2022, https://arxiv.org/abs/2203.05556. Stückweise lineare Kodierung: ein Wert wird ein Vektor über Fächer, jeder Eintrag linear im eigenen Fach. 2022, vor dem Zeitraum, aber die nächste Quelle für „mehrere Zahlen pro Wert, je Stufe linear“. Für uns: die Faltung ist diese Kodierung mit gleich breiten Fächern, nur dass der Fach-Index als Stellen kommt statt als Vektor. Für eine flache Reihe sagt sie nichts: ohne Lücke gibt es keine Fächer.

Was daraus für die offenen Reihen folgt, als Vermutung: Stellen sind der übliche Weg, wenn eine Zahl Schritt und Bereich nicht beide hält. Für flache Lagen gibt keine der Arbeiten eine Form, die 29 und 0,003 gleich laut macht, ohne die Lage wegzuwerfen.

## Schritt 26

Vor dem Lauf. Stellen wie bei der Uhr für die Reihen, die noch eine Zahl sind: `ticker_hold_vol`, `deal_size`, `funding`, `ticker_funding_rate`, `ticker_high_24`. `deal_o` nur gemessen, nicht gewertet: drei Stufen 1, 2, 3, das ist kein Schwanz.

Schnitte: Ende 30, 100, 195 und 199, das letzte ist die letzte Minute im Cache (Minute 198). Fit `_join(Ende − 5, Ende)`, Vorspann `_join(0, Ende − 5)`. Dazu jeder Schnitt mit Ende 5 bis 199, nur für diese kleinen Reihen.

Latte, vor dem Lauf:
- `W = 256` mal die kleinste positive Lücke der verschiedenen Fit-Werte, Mitte der Median der verschiedenen Fit-Werte, `channels()` aus `hound/clock.py` mit diesem `W`.
- Rückbau aus Mitte, `W` und den vier `float32`-Kanälen: Fehler höchstens 1e-4, oder bei `|roh| > 1` relativ höchstens 1e-9. Gezählt legal von n, auf allen verschiedenen Werten von Vorspann und Fit.
- `|Index| < 32 · 64²` auf dem ganzen Vorspann. Jeder Kanal höchstens 2.
- Benachbarte verschiedene Rohwerte bleiben als `float32`-Vierer verschieden, 0 Zusammenlegungen.
- Ein Schritt der Fit-Lücke ist 0,015625 im Fein-Kanal, der Schlüsselabstand dazu ist der aus Schritt 20, Minimum 0,00217. Nicht neu gemessen.
- Kippen: Hat der Fit auf einem Schnitt keine positive Lücke, bekommt die Reihe dort keine Stellen und ist eine Zahl. Das ist Kippen. Eine Reihe, die auf einem der vier Schnitte kippt, überläuft, zusammenlegt oder nicht legal zurückbaut, fällt. Der Durchlauf über alle Enden wird berichtet, er ist die schärfere Probe.

Berichtet, nicht Latte: die kleinste Lücke des Vorspanns in Fein-Einheiten, und wenn sie unter 0,015625 liegt, der Schlüsselabstand auf dem Gitter mit diesem Schritt, Netz Saat 0, Bias Einsen, Token `depth` wie in Schritt 20. Und der Rückbaufehler durch die kleinste Lücke. Die Latte von 1e-4 absolut ist bei `funding` (Betrag 6e-5) leer, sie wäre auch mit der Mitte allein erfüllt.

Erwartet: `deal_size` hält auf allen vier Schnitten, ganze Zahlen, Index höchstens etwa 8. `ticker_hold_vol` hält die Latte, aber die Vorspann-Lücke von 7 liegt unter dem Fit-Schritt, also unter dem Gitter aus Schritt 20. `funding` und `ticker_funding_rate` kippen bei Ende 100, der Fit dort hat einen Wert. `ticker_high_24` kippt bei 100, 195 und 199. Nichts wird eingebaut.

### Ergebnis Schritt 26

Lauf `schritt26.py`, Protokoll `schritt26.txt`. Ein Lauf, die Zahlen unten sind aus diesem Lauf. Ein erster Lauf hatte bei `funding` Gleitkomma-Rauschen der Lücke (9,99999e-7 statt 1e-6) als kleinen Schritt gezählt und das Gitter nur dicht, nicht wie in Schritt 20 abgetastet; danach nur diese Zählung und die Gitter-Zeile geändert, an der Latte nichts. Nichts eingebaut.

| Reihe | Ende 30 | Ende 100 | Ende 195 | Ende 199 | nach der Latte |
| --- | --- | --- | --- | --- | --- |
| `deal_size` | Lücke 1, Index 0..7, 81/81 | 1, 0..7, 124/124 | 1, 0..7, 191/191 | 1, 0..7, 191/191 | bestanden |
| `ticker_hold_vol` | Lücke 14, Index −2..0, 59/59 | 7, −11..2, 145/145 | 7, −31..0, 275/275 | 14, −15..0, 280/280 | bestanden |
| `funding` | 1e-6, 0..0, 6/6 | kippt, Fit ein Wert | 1e-6, 0..0, 43/43 | 1e-6, 0..0, 44/44 | gefallen |
| `ticker_funding_rate` | 1e-6, 0..0, 6/6 | kippt | 1e-6, 0..0, 43/43 | 1e-6, 0..0, 44/44 | gefallen |
| `ticker_high_24` | 4, 0..0, 18/18 | kippt | kippt | kippt | gefallen |
| `deal_o`, nur gemessen | 1, 0..0, 3/3 | 3/3 | 3/3 | 3/3 | wäre bestanden |

Wo die Form greift: Rückbaufehler 0 bei `deal_size` und `ticker_hold_vol`, bei `funding` höchstens 1,7e-19, das ist 1,7e-13 Lücken. Jeder Kanal höchstens 2. 0 Zusammenlegungen. Kein Überlauf.

Durchlauf über jedes Ende 5 bis 199, 195 Schnitte:

| Reihe | kippt | erstes Ende | Vorspann-Schritt unter 0,015625 | kleinster Vorspann-Schritt in Fein | max. `|Index|` |
| --- | --- | --- | --- | --- | --- |
| `deal_size` | 0 | – | 0 | 0,015625 | 7 |
| `ticker_hold_vol` | 4 | 47 | 72 | 6,8e-4 | 31 |
| `funding` | 31 | 15 | 5 | 0,0078 | 0 |
| `ticker_funding_rate` | 25 | 15 | 4 | 0,0078 | 0 |
| `ticker_high_24` | 135 | 7 | 43 | 4,8e-5 | 31 |
| `deal_o` | 3 | 184 | 7 | 0,0078 | 0 |

Überlauf, Zusammenlegung, nicht legal: auf keinem der 195 Schnitte, bei keiner Reihe.

Schlüsselabstand auf dem Fein-Gitter, frisches Netz Saat 0, Bias Einsen, Token `depth`: Schritt 0,015625 ergibt heute Minimum 0,00161, auf demselben Gitter wie in Schritt 20 und dicht. Schritt 20 hatte 0,00217. Das ist ein Bruch der Zahl, nicht der Latte von 1e-3. Nachgerechnet mit den Funktionen aus `schritt20.py`, ohne dessen Datei zu überschreiben: Fein 0,00161, Mitte 0,00982 statt 0,0125, 10 gegen 20 0,0716 statt 0,056. Das Netz hat heute 136 Token. Vermutlich ziehen die 20 Preis-Token aus Schritt 25 die Zufallszahlen anders, nicht geprüft. Die Zahl aus Schritt 20 gilt für das Netz von damals.

Halber Schritt 0,0078: Minimum 8,0e-4, unter 1e-3. Das trifft `ticker_hold_vol` schon auf den bewerteten Schnitten 30 und 199: Fit-Lücke 14, Vorspann-Lücke 7. Im Durchlauf bis 6,8e-4 Fein-Einheiten, Schlüssel 7,0e-5. `ticker_high_24` bei Ende 30: Schritt 3,9e-4, Schlüssel 4,0e-5; im Durchlauf 4,8e-5, Schlüssel 4,8e-6.

Was das heißt. `deal_size` ist die einzige Reihe, die die Latte auf allen vier Schnitten hält und im Durchlauf nirgends kippt, nirgends unter den Fit-Schritt fällt. `ticker_hold_vol` hält die vorab geschriebene Latte, aber der Durchlauf bricht sie: vier Schnitte ohne Fit-Lücke, und auf 72 Schnitten ist ein Vorspann-Schritt kleiner als der Fit-Schritt, der Schlüssel dort unter 1e-3. Die Breite aus dem Fit kennt die kleinere Lücke des Vorspanns nicht. Das ist der Satz aus Toto, auf diesem Band. `funding`, `ticker_funding_rate` und `ticker_high_24` haben keine Stellen-Form, die über die Schnitte hält: der Fit hat zu oft nur einen Wert. Wenn sie kippen, gilt für sie die Latte der flachen Lagen, Schritt 27. Keine Abgabe.

## Schritt 27

Vor dem Lauf. Flache Lagen mit der eingebauten Abbildung, nichts geändert. Auf den Schnitten 30, 100, 195, 199 jede Reihe im Cache, deren Fit `_kind` flach ist. `parameters(Fit, Vorspann)` gibt dann `_flat(Fit)`, das sieht den Vorspann nicht. Die Abbildung wird auf jeden verschiedenen Wert von Vorspann und Fit gelegt.

Latte, vor dem Lauf:
- Verschiedene Stufen auf Vorspann und Fit bleiben nach der Abbildung in `float32` verschieden, 0 Zusammenlegungen.
- Die Abbildung ist nicht konstant 1.
- `|Blick|` jeder Stufe ungleich 0 wird berichtet, nicht in [0,5, 4] gezwungen.
- 10 gegen 20, relativer Schlüsselabstand mindestens 1e-3, frisches Netz Saat 0, Bias Einsen. Die Abbildung bleibt, aber das Netz hat sich seit Schritt 20 geändert (Schritt 26), darum neu gerechnet: einmal Blick 10 gegen 20 auf `depth_version` wie früher, einmal einsame 10 gegen einsame 20 durch `_flat`, auf dem Token `funding_max_rate`.

Berichtet, nicht Latte: wie laut eine Stufe ist, als relativer Schlüsselabstand zum Blick 0 auf demselben Token. Und bei `ticker_high_24` der kleinste Abstand benachbarter Stufen in `float32`-Stufen und im Schlüssel.

Erwartet: alle Stufen bleiben getrennt, `ticker_high_24` knapp, Lücke 0,1 bei 5e4 ist im Blick 2e-6, eine `float32`-Stufe bei 11,5 ist 9,5e-7. Keine Abbildung ist 1. `funding_next_settle_ms` 28,9, `ticker_low_24` 11,4, `funding_max_rate` 0,003, `funding_min_rate` −0,003, `funding_type` 0. 10 gegen 20 hält, die einsamen Stufen leiser als die rohen, weil `asinh` 10 und 20 auf 3,0 und 3,7 legt. 29 liegt weit vom Schlüssel für 0, 0,003 nahe daran. Das ist die Bauart aus xVal, eine Grenze, kein Fehler. Benachbarte Stufen von `ticker_high_24` sind im Schlüssel nicht zu trennen, das hat Schritt 16 schon gesehen.

### Ergebnis Schritt 27

Lauf `schritt27.py`, Protokoll `schritt27.txt`. Bestanden, 0 von 29 Zeilen gefallen. Nichts geändert, nichts eingebaut.

Jede flache Reihe bekommt `asinh` mit Mitte 0, Skala 1. Keine ist konstant 1. Verschiedene Stufen bleiben in `float32` verschieden, auf allen vier Schnitten: `ticker_high_24` 18 Stufen bei Ende 100, 59 bei 195 und 199, `funding` und `ticker_funding_rate` 15 Stufen bei Ende 100, je 0 Zusammenlegungen.

| Reihe | Blick | laut gegen Blick 0 |
| --- | --- | --- |
| `funding_next_settle_ms` | 28,91 | 1,69 |
| `ticker_high_24` | 11,50 bis 11,53 | 1,75 |
| `ticker_low_24` | 11,43 | 1,47 |
| `depth_flag` | 1,818 | 1,15 |
| `funding_max_rate` | 0,003 | 0,00245 |
| `funding_min_rate` | −0,003 | 0,00376 |
| `funding_type` | 0 | 0 |
| `funding` bei Ende 100 | 1,8e-5 bis 3,3e-5 | 9e-6 bis 1,7e-5 |

„Laut gegen Blick 0“ ist der relative Schlüsselabstand zum Blick 0 auf demselben Token. Auf einem Token gemessen (`funding_max_rate`): 0,003 gibt 0,00245, 1 gibt 0,97, 11,4 gibt 1,68, 28,9 gibt 1,71. Eine flache Lage von 29 und eine von 0,003 sind nicht gleich laut, um den Faktor rund 700. Ab etwa 10 ist der Schlüssel gesättigt, 11,4 und 28,9 liegen fast gleich weit von 0. Das ist die Bauart aus xVal. Eine Grenze, kein Fehler, und nicht durch eine Abbildung auf 1 zu beheben.

10 gegen 20: Blick 10 gegen 20 auf `depth_version` 0,0716. Einsame 10 gegen einsame 20 durch `_flat`, Blick 2,998 gegen 3,690, auf `funding_max_rate` 0,0729. Beide über 1e-3. Die 0,056 aus Schritt 20 kommen auf dem heutigen Netz nicht mehr heraus, siehe Schritt 26.

Was trotzdem nicht hält, berichtet, nicht Latte: benachbarte Stufen von `ticker_high_24` liegen 2 `float32`-Stufen auseinander, im Schlüssel 1,4e-7 bis 1,5e-7. Bei `funding` als flache Reihe bei Ende 100 liegen Nachbarn im Schlüssel bei 4,5e-7, und die ganze Reihe liegt bei 1e-5 vom Schlüssel für 0. Dieselbe Reihe hat bei Ende 195 eine affine Form mit Vorspann-Gipfel 87 (Schritt 21). Je nach Schnitt ist `funding` unhörbar oder der lauteste Druck. Das kommt aus dem Kippen in Schritt 26, die flache Latte sieht es nicht. Keine Abgabe.

## Schritt 28

Vor dem Lauf. Zwei Messungen, eine Latte.

Refit. Zwei Paare aufeinanderfolgender Schnitte: Ende 190 dann 195 (Fit 185..189, dann 190..194), und Ende 195 dann 199. Eine Uhr, `depth_ts_ns`, und ein Preis, `depth_bid`. Gezählt werden die verschiedenen Rohwerte, die beide Schnitte sehen, also `_join(0, erstes Ende)`, und wie viele davon nach dem Refit einen anderen `float32`-Vierer haben. Getrennt: nur fein anders, Index anders. Erwartet: fast alle, weil die Mitte um Minuten wandert und eine Verschiebung selten ein Vielfaches von `W` ist.

Latte für die eingefrorene Mitte, vor dem Lauf: Mitte und `W` des ersten Schnitts, angelegt auf alle verschiedenen Werte des zweiten Schnitts. Bestanden, wenn der Rückbau legal ist für n von n, 0 `float32`-Zusammenlegungen, `|Index| < 32 · 64²`, jeder Kanal höchstens 2, und die kleinste Fit-Lücke des zweiten Schnitts im Fein-Kanal mindestens 0,015625 ist. Bei der Uhr ist `W` fest, dort zählt nur die Mitte. Auch wenn das hält, wird nichts eingefroren und nichts eingebaut. Hält es nicht, bleibt der Refit eine offene Grenze.

Überlauf. Index der acht Uhren auf der ganzen Reichweite im Cache, Minuten 0 bis 198, `_join(0, 199)`, mit der Mitte der Schnitte Ende 5, 195 und 199. Dazu die fünf Preise mit Mitte und `W` der Schnitte Ende 30, 195, 199. Bestanden heißt `|Index| < 131 072`. Darüber ist es ein Bruch der eingebauten vier Kanäle auf diesem Band, und es kommt kein fünfter Kanal in Produktion. Erwartet: 199 Minuten sind höchstens rund 46 650 Fenster, also unter 131 072, etwa um den Faktor 2,8. Das Band ist 3,3 Stunden, nicht 9,3. `depth_version` bleibt bei etwa 27 000.

### Ergebnis Schritt 28

Lauf `schritt28.py`, Protokoll `schritt28.txt`. Die Ziffern kommen aus einer Fassung von `channels()` über Felder; sie ist im Lauf gegen `clock.channels` geprüft, auf allen Werten bis 30 000 und auf 30 000 gleichmäßig gezogenen bei mehr. Nichts eingefroren, nichts eingebaut.

Refit. Jeder geteilte Rohwert bekommt einen anderen Vierer.

| Reihe | Paar | Mitte vorher → nachher | geteilte Werte | anderer Vierer | davon Index anders |
| --- | --- | --- | --- | --- | --- |
| `depth_ts_ns` | 190 → 195 | +275,9 s | 390 923 | 390 923 | 390 923 |
| `depth_bid` | 190 → 195 | 50 510,5 → 50 470, `W` 25,6 beide | 23 455 | 23 455 | 23 455 |
| `depth_ts_ns` | 195 → 199 | +226,5 s | 397 323 | 397 323 | 397 323 |
| `depth_bid` | 195 → 199 | 50 470 → 50 439,65 | 23 458 | 23 458 | 23 458 |

Die Mitte wandert um mehr als ein Fenster, also ändert sich bei jedem Wert der Index, und weil die Verschiebung kein Vielfaches von `W` ist, auch fein. Derselbe Stempel ist nach fünf Minuten ein anderes Token-Quartett.

Eingefrorene Mitte, Latte vorab: bestanden auf beiden Paaren, beiden Reihen. Rückbau legal 397 323 von 397 323, 23 458 von 23 458, 400 305 von 400 305, 23 458 von 23 458. 0 Zusammenlegungen, Kanal höchstens 2. Fit-Lücke des zweiten Schnitts im Fein-Kanal 0,015625, weil die Lücke von `depth_bid` auf beiden Schnitten 0,1 ist und die Uhr `W` fest hat. Der Fit des zweiten Schnitts liegt mit der alten Mitte bei Index 601 bis 1768 (Uhr) und −478 bis 3 (`depth_bid`), nicht mehr um 0.

Was das heißt: Auf diesen zwei Paaren würde eine eingefrorene Mitte zurückbauen und trennen. Daraus folgt kein Einfrieren. Die Latte prüft zwei Paare und zwei Reihen. Bei `ticker_hold_vol` wechselt die Fit-Lücke zwischen 7 und 14 (Schritt 26); ein eingefrorenes `W` aus einem Fenster mit Lücke 14 legt später jede Lücke von 7 auf den halben Fein-Schritt, Schlüssel 8e-4. Und eine eingefrorene Mitte hält nur 9,3 Stunden. Der Refit bleibt eine offene Grenze: dieselbe Zahl hat zu jeder Zeile andere Kanäle. Das Netz muss die Kanäle relativ zur Mitte lesen, und die Mitte steht nicht im Token.

Überlauf. Ganze Reichweite, Minuten 0 bis 198, 3,3 Stunden. 0 Zeilen über der Grenze.

| Reihe | Mitte aus Ende 5 | aus 195 | aus 199 |
| --- | --- | --- | --- |
| `depth_ts_ns` | −617..45 795 | −45 008..1404 | −45 893..519 |
| `depth_cts_ns` | −619..45 793 | −45 016..1397 | −45 893..519 |
| größte unter allen acht Uhren | 45 938 (`funding_ts_ns`) | 45 119 (`ticker_ts_ns`) | 45 953 (`index_ts_ns`) |

`|Index|` bleibt auf diesem Band höchstens 45 953, unter 131 072, um den Faktor 2,85. Jeder Kanal höchstens 2. Preise, Mitte und `W` aus Ende 30, 195, 199: `depth_version` bis 27 333, `depth_bid_size` bis 1175, `depth_bid` und `depth_ask` bis 800. Kein Bruch auf diesem Band. Die Grenze bleibt: ein Lauf, der mehr als rund 9,3 Stunden hinter oder vor der Mitte liest, läuft über. Das Band ist zu kurz, um das zu treffen. Gemessen, nicht gebraucht: für die Uhren reichen auf diesem Band zwei Stellen unter `top`, so wie eingebaut.

## Stand nach Schritt 28

Keine Abgabe. Nicht jede Reihe ist optimal skaliert, und das hier sagt das nicht.

- `deal_size`: Stellen mit `W = 256 · 1` halten die Latte auf vier Schnitten und auf allen 195 Schnitten im Durchlauf. Ein Kandidat, nicht eingebaut. Der Schlüsselabstand für 0,015625 ist auf dem heutigen Netz 0,00161, nicht 0,00217.
- `ticker_hold_vol`: hält die vorab geschriebene Latte, bricht im Durchlauf. Vier Schnitte ohne Fit-Lücke, 72 mit einer Vorspann-Lücke unter dem Fit-Schritt, Schlüssel bis 7e-5. Keine Form, die hält.
- `funding`, `ticker_funding_rate`: kippen auf 31 und 25 von 195 Schnitten. Als flache Reihe getrennt, aber unhörbar, als bewegte Reihe Gipfel 87. Keine Form, die hält.
- `ticker_high_24`: kippt auf 135 von 195 Schnitten. Als flache Reihe 59 Stufen getrennt, 2 `float32`-Stufen, Schlüssel 1,4e-7. Keine Form, die hält.
- Flache Lagen: halten die flache Latte. 29 und 0,003 sind um den Faktor rund 700 verschieden laut. Grenze.
- Refit: jeder Wert ändert seinen Vierer. Offene Grenze.
- Überlauf: auf diesem Band nicht, 45 953 von 131 072.
- `depth_version` bleibt wie in Schritt 22 bis 25: vier Drucke, keine Ein-Zahl-Form. `deal_o` nur gemessen.

## Abnahme nach Schritt 28

Nachgerechnet, nicht aus dem Bericht übernommen. Produktionscode ist seit 18:49 UTC unverändert. `schritt26.py` ist später. Der Schlüsselabstand auf dem Fein-Gitter, Saat 0, ist 0,001608, die Index-Stelle 0,00982. `Embedding` wird vor `look` aus der Vokabulargröße gezogen, darum gilt 0,00217 aus Schritt 20 für dieses Netz nicht mehr. Ein voller Fein-Schritt bleibt über 1e-3. Ein halber Schritt liegt bei 8,0e-4, darunter.

Angenommen. `deal_size` hält Latte und Durchlauf, bleibt ein Kandidat, wird nicht eingebaut. `ticker_hold_vol` fällt, weil der Vorspann enger ist als der Fit. `funding`, `ticker_funding_rate` und `ticker_high_24` haben keine Stellen-Form über die Schnitte. Die flache Latte trennt Stufen und ist nicht die Hörbarkeit: Nachbarn von `ticker_high_24` liegen im Schlüssel bei 1,4e-7, 29 und 0,003 um etwa das 700-fache auseinander. Refit bleibt offen. Überlauf auf diesem Band nicht, Index höchstens 45 953. Keine Abgabe.

## Schritt 29

Vor dem Lauf. Neues Band auf R2, kein Iceberg-Hint mehr, Parquet unter `warehouse/<tabelle>/`. Die Chunk-Enden der Depth-Dateien laufen von 1797532087077 bis 1797575440916, 12,04 Stunden, 9644 Dateien, vier Farmer. Symbol 187 ist auf jedem Farmer. Der alte Cache `/tmp/starbit-skala-2` wird nicht angefasst.

Latte der Uhren, wie der Blick sie legt: Mitte ist der Median der verschiedenen Werte der letzten 5 Minuten, Breite fest 0,256 s, vier Kanäle. Bestanden heißt `|Index|` des ganzen Vorspanns unter 131 072, Rückbau legal, 0 Zusammenlegungen der `float32`-Vierer. Zwölf Stunden sind mehr als 9,3. Liegt der Anfang weiter als 9,3 Stunden vor der Mitte, ist das ein Bruch der eingebauten vier Kanäle. Kein fünfter Kanal in diesem Lauf.

Die vier Reihen `ticker_hold_vol`, `funding`, `ticker_funding_rate`, `ticker_high_24`. Die Breite ist die kleinste positive Lücke aller verschiedenen Werte bis zum Stempel, nicht nur der letzten fünf Minuten. Hat der Fit mindestens zwei Werte, ist die Mitte deren Median, sonst der Median von allem bis zum Stempel. Dieselbe Latte: Rückbau legal, `|Index|` unter 131 072, 0 Zusammenlegungen, ein Schritt dieser Lücke ist 0,015625 im Fein-Kanal. Ohne positive Lücke bis zum Stempel bleibt die Reihe eine Zahl. Schnitte jede Stunde. `deal_size` wird mit derselben Breite nur gemessen.

Die übrigen Zahlenreihen auf Deal, Ticker, Fair, Index und Funding werden mit der eingebauten `parameters` auf dem letzten Schnitt gegen die Latte aus Schritt 21 gelegt. Das Buch aus der Depth (Preis und Größe) fehlt in diesem Lauf, weil es den Rest der Depth-Datei zieht. Nichts wird eingebaut.

### Ergebnis Schritt 29

Lauf `runs/table/schritt29.py`, Protokoll `runs/table/schritt29.txt`. Ende mit Code 0. Gelesen als ganzes Objekt, 64 Arbeiter, 16 S3-Threads. Dieselben Spalten, dieselbe Latte. Nichts eingebaut.

Symbol 187, 12,059 Stunden. Zeilen: Ticker 39 473, Funding 2 628, Deal 15 570, Fair 22 048, Index 11 918, Depth 3 177 278. Depth-Empfang 1797532087313 bis 1797575439375.

Uhren. Alle acht brechen die Grenze 131 072. Rückbau legal, 0 Zusammenlegungen der `float32`-Vierer. Der Bruch ist der Index, nicht eine Kollision.

| Reihe | verschiedene Werte | Index | Maximum | über 131 072 |
| --- | --- | --- | --- | --- |
| `ticker_ts_ns` | 18 549 | −168 786..586 | 168 786 | ja |
| `funding_ts_ns` | 1 239 | −168 518..466 | 168 518 | ja |
| `deal_ts_ns` | 7 087 | −168 756..564 | 168 756 | ja |
| `deal_cts_ns` | 7 087 | −168 756..564 | 168 756 | ja |
| `fair_ts_ns` | 9 976 | −168 897..439 | 168 897 | ja |
| `index_ts_ns` | 5 754 | −168 701..535 | 168 701 | ja |
| `depth_ts_ns` | 179 942 | −168 785..559 | 168 785 | ja |
| `depth_cts_ns` | 178 061 | −168 764..580 | 168 764 | ja |

Die Mitte liegt in den letzten fünf Minuten. Der Anfang liegt rund 12 Stunden davor, der Index bei etwa 169 000. Vier Kanäle tragen 131 072. Kein fünfter Kanal in diesem Lauf.

Vier Reihen, Breite aus jeder Lücke bis zum Stempel, zwölf Stundenschnitte. `ticker_hold_vol`, `funding`, `ticker_funding_rate` und `deal_size`: 12 von 12 kodiert, 0 flach, 0 über der Grenze, 0 Zusammenlegungen. `ticker_high_24`: 11 kodiert, 1 Schnitt ohne positive Lücke, der bleibt eine Zahl, 0 über der Grenze, 0 Zusammenlegungen. Die Latte hält. Nichts eingebaut.

Eingebaute Ein-Zahl-Regel, letzter Schnitt, Latte aus Schritt 21. Halten: `deal` (`asinh2`), `deal_m`, `deal_o`, `deal_t`, `fair` (`asinh2`), `ticker`, `ticker_ask1`, `ticker_bid1`, `ticker_fair_price`, `ticker_rise_fall_rate`, `ticker_rise_fall_value`. Als flach gewertet, nicht als bewegte Latte: `funding_next_settle_ms` (Gipfel 28,9), `funding_type`, `ticker_low_24` (Fit-Gipfel 0,004). Kein Fit in den letzten fünf Minuten: `funding_max_rate`, `funding_min_rate`.

Brechen die Latte: `deal_trade_id` (Vorspann-Gipfel 672 bei Fit 2,1), `index` (`asinh_z`, 13,7 bei 1,3), `ticker_index_price` (13,4 bei 1,3), `ticker_max_bid_price` (13,3 bei 1,2), `ticker_min_ask_price` (13,4 bei 1,3), `ticker_amount24` (2 Zusammenlegungen, Vorspann 5724), `ticker_volume24` (4 Zusammenlegungen, Fit-Gipfel 2691).

Das Buch aus der Depth, Preis und Größe, ist nicht gemessen.

## Abnahme nach Schritt 29

Die Zahl aus `schritt29.txt`, nicht aus dem Bericht geraten. Die vier eingebauten Kanäle halten dieses Band nicht. Größter Index 168 897 bei `fair_ts_ns`, Grenze 131 072. Rückbau und Trennung halten, der obere Kanal verlässt damit den Bereich, für den das Gitter gemessen wurde. Kein fünfter Kanal in diesem Lauf, nichts geändert.

Die vier offenen Reihen und `deal_size` halten die vor dem Lauf geschriebene Stellen-Latte auf den zwölf Stunden. `ticker_high_24` hat einen Schnitt ohne Lücke, der bleibt eine Zahl. Kandidaten, nicht eingebaut. Die Ein-Zahl-Regel hält nicht für Handelsnummer, Volumen, Umsatz und die `asinh_z`-Preise um den Index. Depth-Preis und Depth-Größe fehlen. Keine Abgabe.

## Schritt 30

Vor dem Lauf. Schritt 29: Index bis 168 897, vier Kanäle tragen 131 072. Die Fensterbreite bleibt 0,256 s. Eine Millisekunde ist darin der Fein-Schritt 0,015625, und der hat die Schlüssel-Latte gehalten. Eine Stelle kommt dazu: `fine`, `mid0`, `mid1`, `mid2`, `top`. Fünf Kanäle tragen `|Index| < 32 · 64³ = 8 388 608`, etwa 25 Tage. Für 168 897 ist `mid2` 0,5625 und `top` 0.

Latte der acht Uhren, dasselbe Band, dieselbe Mitte wie Schritt 29 (Median der verschiedenen Werte der letzten fünf Minuten). Bestanden heißt Rückbau legal, 0 Zusammenlegungen der `float32`-Fünfer, `|Index|` unter 8 388 608, jeder Kanal höchstens 2. Die fünfte Stelle steht vor diesem Lauf im Blick. Sonst wird nichts eingebaut.

Die vier Reihen und `deal_size` mit der Breitenregel aus Schritt 29, jetzt fünf Kanäle, zwölf Stundenschnitte. Die übrigen Zahlenreihen gegen die Latte aus Schritt 21, letzter Schnitt. Dazu das Buch aus derselben Depth-Datei: `depth_bid`, `depth_ask`, `depth_bid_size`, `depth_ask_size`, `depth_version` mit der eingebauten Preis-Breite, 256 mal die kleinste positive Lücke der letzten fünf Minuten, und `depth_order_count`, `depth_flag` als eine Zahl.

### Ergebnis Schritt 30

Lauf `runs/table/schritt30.py`, Protokoll `runs/table/schritt30.txt`. Ende mit Code 0. Dieselbe Farm, Symbol 187, 12,059 Stunden. Nichts außer der fünften Stelle eingebaut.

Uhren. Alle acht unter der Grenze. Rückbau legal, 0 Zusammenlegungen, Kanal höchstens 2. Größter Index 168 897 bei `fair_ts_ns`, Grenze 8 388 608.

| Reihe | Index | Maximum | über der Grenze |
| --- | --- | --- | --- |
| `ticker_ts_ns` | −168 786..586 | 168 786 | nein |
| `funding_ts_ns` | −168 518..466 | 168 518 | nein |
| `deal_ts_ns` | −168 756..564 | 168 756 | nein |
| `deal_cts_ns` | −168 756..564 | 168 756 | nein |
| `fair_ts_ns` | −168 897..439 | 168 897 | nein |
| `index_ts_ns` | −168 701..535 | 168 701 | nein |
| `depth_ts_ns` | −168 785..559 | 168 785 | nein |
| `depth_cts_ns` | −168 764..580 | 168 764 | nein |

Vier Reihen und `deal_size`, fünf Kanäle, zwölf Stundenschnitte. `ticker_hold_vol`, `funding`, `ticker_funding_rate`, `deal_size`: 12 von 12, 0 über der Grenze, 0 Zusammenlegungen. `ticker_high_24`: 11 kodiert, 1 Schnitt ohne Lücke. Nicht eingebaut.

Buch, Breite 256 mal die kleinste positive Lücke der letzten fünf Minuten. Depth 3 177 278 Zeilen, 1 591 493 Bid, 1 585 785 Ask, keine andere Seite.

| Reihe | verschiedene Werte | Lücke | Index max | legal | Zusammenlegungen |
| --- | --- | --- | --- | --- | --- |
| `depth_bid` | 1 019 | 1e-6 | 1 407 | 1 019/1 019 | 0 |
| `depth_ask` | 1 085 | 1e-6 | 2 685 | 1 085/1 085 | 0 |
| `depth_bid_size` | 268 472 | 1 | 1 733 044 | alle | 0 |
| `depth_ask_size` | 273 334 | 1 | 1 675 588 | alle | 0 |
| `depth_version` | 1 439 281 | 1 | 2 396 899 | alle | 0 |

`depth_version` liegt bei 2,4 Millionen von 8,4 Millionen. Das ist der engste Kanal in diesem Lauf. `depth_flag` und `depth_order_count` halten die Ein-Zahl-Latte.

Ein-Zahl-Latte, letzter Schnitt, unverändert gegen Schritt 29. Brechen: `deal_trade_id` (Vorspann 672 bei Fit 2,1), `index`, `ticker_index_price`, `ticker_max_bid_price`, `ticker_min_ask_price` (Vorspann um 13 bei Fit um 1,3), `ticker_amount24` (2 Zusammenlegungen, Vorspann 5724), `ticker_volume24` (4 Zusammenlegungen, Fit-Gipfel 2691). Kein Fit: `funding_max_rate`, `funding_min_rate`.

## Abnahme nach Schritt 30

Die Zahl aus `schritt30.txt`. Die fünf Kanäle halten die acht Uhren auf diesem Band. Index höchstens 168 897, Grenze 8 388 608, Rückbau vollständig, keine Zusammenlegung, Kanal höchstens 2. Dieselbe Latte hält das Buch: Preis, Größe und `depth_version`. Der engste ist `depth_version` mit 2 396 899. Die vier offenen Reihen und `deal_size` halten weiter, bleiben Kandidaten. Die Ein-Zahl-Regel bricht an Handelsnummer, Volumen, Umsatz und den Index-Preisen. Keine Abgabe.

## Schritt 31

Vor dem Lauf. Sieben Reihen bleiben eine Zahl und brechen die Latte aus Schritt 21 auf diesem Band. `deal_trade_id` hat den Vorspann 672 bei einem Fit-Gipfel von 2,1. `ticker_amount24` und `ticker_volume24` legen Werte in `float32` zusammen, der Vorspann von `amount24` liegt bei 5724. `index`, `ticker_index_price`, `ticker_max_bid_price` und `ticker_min_ask_price` liegen mit `asinh_z` knapp über dem Zehnfachen des Fit-Gipfels. Die letzten fünf Minuten setzen die Lautstärke. Die früheren Drucke teilen sie nicht. Eine weitere Ein-Zahl-Form ändert das nicht: die Uhren und das Buch sind an derselben Stelle auf fünf Kanäle gegangen.

Dieselben fünf Kanäle, Fensterbreite bleibt bei den Uhren. Für diese sieben ist die Breite 256 mal die kleinste positive Lücke aller verschiedenen Werte bis zum Stempel, die Mitte der Median der letzten fünf Minuten, sonst der Median von allem bis dahin. Das ist die Regel, die bei `ticker_hold_vol` die kleinere Lücke im Vorspann gesehen hat. Kein sechster Kanal in diesem Lauf.

Latte, zwölf Stundenschnitte, wie die vier Reihen: Rückbau legal, 0 Zusammenlegungen der `float32`-Fünfer, `|Index|` unter 8 388 608, jeder Kanal höchstens 2. Ohne positive Lücke bleibt die Reihe eine Zahl. Die übrigen Reihen laufen mit derselben Latte wie Schritt 30 noch einmal mit. Sonst wird nichts eingebaut.

### Ergebnis Schritt 31

Lauf `runs/table/schritt31.py`, Protokoll `runs/table/schritt31.txt`. Ende mit Code 0, 22,5 Minuten. Dieselben Uhren- und Buchzeilen wie Schritt 30, Zeichen für Zeichen. Bid plus Ask ist 3 177 278, gleich der Depth-Zeilenzahl, keine andere Seite.

Die sieben Reihen, zwölf Stundenschnitte, fünf Kanäle: `deal_trade_id`, `ticker_volume24`, `ticker_amount24`, `index`, `ticker_index_price`, `ticker_max_bid_price`, `ticker_min_ask_price`. Je 12 kodiert, 0 flach, 0 über 8 388 608, 0 Zusammenlegungen.

Acht Uhren: größter Index 168 897, Grenze 8 388 608, Rückbau vollständig, 0 Zusammenlegungen, Kanal 2. Buch: `depth_bid` 1 407, `depth_ask` 2 685, Größen 1 733 044 und 1 675 588, `depth_version` 2 396 899. Alle legal, 0 Zusammenlegungen.

Vier Reihen und `deal_size`: 12 von 12, außer `ticker_high_24` mit 11 und einem Schnitt ohne Lücke. Ein-Zahl-Latte auf dem letzten Schnitt: jede bewertete Reihe `ok 1`. Keine Zeile im Fit: `funding_max_rate`, `funding_min_rate`.

## Abnahme nach Schritt 31

Die Datei gegen die Latte gelegt, nicht aus dem Bericht abgeschrieben. Die sieben Reihen halten die vor dem Lauf geschriebene Stellen-Latte auf diesem Symbol und diesem Band. Die Uhren und das Buch reproduzieren Schritt 30. Die vier Reihen und `deal_size` halten weiter und sind nicht die eingebaute Breite. `ticker_high_24` hat einen Schnitt ohne Lücke. `funding_max_rate` und `funding_min_rate` sind nicht geprüft. Die Ein-Zahl-Latte ist ein Schnitt, nicht zwölf. Keine Abgabe.

## Schritt 32

Vor dem Lauf. Zwei Korrekturen, sonst dieselbe Farm und derselbe Leser.

`ticker_hold_vol`, `funding`, `ticker_funding_rate`, `ticker_high_24` und `deal_size` stehen vor diesem Lauf in `WIDE`. Dieselbe Breite wie die sieben: 256 mal die kleinste positive Lücke aller verschiedenen Werte bis zum Stempel, fünf Kanäle, Mitte aus den letzten fünf Minuten. Schritt 31 hat diese Latte gehalten. Ein Schnitt ohne positive Lücke bleibt eine Zahl.

Die Reihen, die eine Zahl bleiben, werden auf jedem der zwölf Stundenschnitte gegen die Latte aus Schritt 21 gelegt, nicht nur auf dem letzten. Hat ein Schnitt in den letzten fünf Minuten keine Zeile, und davor sind welche gedruckt, ist der Fit alles bis zum Stempel. So macht es der Blick. Nur eine Reihe ohne jede endliche Zeile bis zum Stempel bleibt unbewertet.

Latte der Stellen wie Schritt 31. Latte der einen Zahl: auf jedem Schnitt mit mindestens einer Zeile entweder flach und nicht auf 1 gelegt, oder 0 Zusammenlegungen, Fit-Gipfel in [0,5, 4], Vorspann höchstens das Zehnfache. Bestanden heißt, kein Schnitt bricht. Die wandernde Mitte wird nicht angefasst. Kein sechster Kanal, kein zweites Symbol. Sonst wird nichts eingebaut.

### Ergebnis Schritt 32

Lauf `runs/table/schritt32.py`, Protokoll `runs/table/schritt32.txt`. Ende mit Code 0. Dieselben Uhren und dasselbe Buch wie Schritt 30 und 31.

Die zwölf Stellen-Reihen: elf davon 12 von 12 kodiert, 0 über der Grenze, 0 Zusammenlegungen. `ticker_high_24`: 11 kodiert, 1 Schnitt ohne positive Lücke.

Ein-Zahl-Reihen, zwölf Schnitte: `deal`, `deal_m`, `deal_o`, `deal_t`, `fair`, `ticker`, `ticker_ask1`, `ticker_bid1`, `ticker_fair_price`, `ticker_low_24`, `ticker_rise_fall_rate`, `ticker_rise_fall_value`, `funding_next_settle_ms`, `funding_type`, `depth_flag`, `depth_order_count`. Kein Schnitt bricht. `funding_next_settle_ms` und `funding_type` sind auf allen zwölf Schnitten flach. `ticker_low_24` auf zwei, `deal_m` auf vier, `deal_o` auf fünf, `depth_flag` auf acht.

`funding_max_rate` und `funding_min_rate`: 12 leere Schnitte. Drei Stichproben aus den Funding-Dateien: wo Symbol 187 eine Zeile hat, ist `rate` gefüllt und `max_rate` wie `min_rate` null.

## Abnahme nach Schritt 32

Die Datei gegen die Latte gelegt. Die fünf neu in den Blick genommenen Reihen halten auf diesem Band, zusammen mit den sieben davor. Die Ein-Zahl-Latte hält auf zwölf Schnitten, nicht nur auf dem letzten. `ticker_high_24` hat einen Schnitt ohne Lücke, wie die Regel sagt. `funding_max_rate` und `funding_min_rate` sind in den Daten null, kein Skalenfehler. Die wandernde Mitte ist nicht gemessen und nicht eingebaut. Keine Abgabe.

## Schritt 33

Vor dem Lauf. Nur die Uhren, nur die Rechnung. Kein Lesen der zwölf Stunden, außer einem `ts_ns` aus einer Ticker-Datei, damit die Größenordnung ein echter Druck ist. `clock.py` bleibt bei drei Mittelstellen. Nichts wird eingebaut.

Die Form steht nur in diesem Skript: Ursprung 0, `W` bleibt 256 000 000 ns, die Stellen wie `channels`, mit drei, vier und fünf Mittelstellen.

Latte. Die Fassung mit drei Mittelstellen trifft `channels` auf jedem Probestempel. Der ganzzahlige Rückbau ist exakt für 0, für die Mitte des ersten Fensters, für dieselbe plus 1 ms, für Anfang und Ende des Bandes in ns (`BEGIN` und `END - 1`, mal 1 000 000) und für den gespiegelten Anfang. Der Rückbau über `float64` ist legal nach der Regel aus Schritt 17. Der Fein-Abstand von 1 ms ist 0,015625. Dieselbe Zahl zweimal gibt dieselben Kanäle. Am Bandanfang und am Bandende liegt der Index bei drei und bei vier Mittelstellen auf oder über `32 · 64` hoch die Zahl der Mittelstellen. Bei fünf Mittelstellen liegt er darunter, und jeder Kanal höchstens 2. Trifft der Leser einen `ts_ns` von Symbol 187, gilt für ihn dieselbe Grenze. `MIDS` bleibt 3.

Berichtet, nicht Latte: der absolute `float64`-Fehler in ns.

### Ergebnis Schritt 33

Lauf `runs/digits/schritt33.py`, Protokoll `runs/digits/schritt33.txt`. Ende mit Code 0.

Drei Mittelstellen treffen `channels` auf den sechs Probestempeln. Ganzzahliger Rückbau exakt, `float64`-Fehler 0 ns. Fein-Schritt 0,015625. `MIDS` bleibt 3.

Bandanfang Index 7 021 609 481, Bandende 7 021 779 066. Drei Mittelstellen tragen 8 388 608, vier tragen 536 870 912. Der Index liegt über beiden Grenzen. Der Kanal geht auf 1674 und auf 26,1. Fünf Mittelstellen tragen 34 359 738 368. Der Index liegt darunter, Kanal 1,5 und 1,8125.

Echter `ts_ns` 1 797 532 622 304 000 000 aus einer Ticker-Datei, Index 7 021 611 806. Drei und vier darüber, fünf darunter, Kanal 0,75.

## Abnahme nach Schritt 33

Die Datei gegen die Latte gelegt. Ursprung 0 mit fünf Mittelstellen hält diese Stempel, drei und vier nicht. Nichts eingebaut. Die Stellen sind Schritt 34.

## Schritt 34

Vor dem Lauf. Nur `WIDE` und `PRICE`. Dieselbe Farm, derselbe Leser, zwölf Stundenschnitte. Keine Uhren, keine Ein-Zahl-Latte. Nichts wird eingebaut.

Für `WIDE` ist die Lücke der Regel die kleinste positive Lücke aller verschiedenen Werte bis zum Schnitt. Für `PRICE` ist es die kleinste positive Lücke der letzten fünf Minuten. Die andere Lücke wird daneben berichtet.

Gezählt pro Reihe: wie oft die Lücke der Regel von einem Schnitt zum nächsten kleiner wird, die kleinste Lücke gegen die erste, der Fein-Schritt `kleinste / erste · 0,015625`, der größte `|Index|` bei Mitte 0 mit `W = 256 ·` der Lücke dieses Schnitts, gegen 8 388 608.

Die feste Mitte 0 auf den heutigen fünf Kanälen gilt hier nur, wenn die Lücke der Regel nie unter die erste fällt und der Index unter 8 388 608 bleibt. Fällt der Fein-Schritt unter 0,015625, ist ein festgenageltes `W` vom ersten Schnitt durch. Liegt der Index darüber, reichen fünf Kanäle bei Mitte 0 nicht. Die Zahl der Mittelstellen, die den Index tragen würde, wird berichtet und nicht eingebaut.

### Ergebnis Schritt 34

Lauf `runs/table/schritt34.py`, Protokoll `runs/table/schritt34.txt`. Ende mit Code 0. Depth-Zeilen 3 177 278, Bid 1 591 493, Ask 1 585 785, andere Seite 0.

Regel der Stellen, Lücke aller Werte bis zum Schnitt. Lücke steht und Index unter 8 388 608: `ticker_volume24` 233 868, `index` 1 424, `ticker_index_price` 1 423, `ticker_max_bid_price` 1 708, `ticker_min_ask_price` 1 139, `funding` 2, `ticker_funding_rate` 2, `deal_size` 1 802. Fein-Schritt 0,015625.

Lücke wird kleiner, Fein-Schritt darunter, Index passt: `ticker_amount24` 0,00448 dann 0,001, Schritt 0,00349, Index 2 790 322. `ticker_hold_vol` 5439 dann 7, Schritt 2,01e-5, Index 57 459. `ticker_high_24` 0,35513 dann 0,0001, Schritt 4,40e-6, Index 14, ein Schnitt ohne Lücke.

Index darüber, Lücke 1 steht: `deal_trade_id` 68 164 791. Vier Mittelstellen tragen 536 870 912.

Die Fit-Lücke daneben schrumpft auch, wo die Lücke aller Werte steht: `deal_trade_id` 701 dann 1, `ticker_volume24` 1141 dann 1.

Regel des Buchs, Lücke der letzten fünf Minuten. Lücke steht, Index darunter: `depth_bid` 1 405, `depth_ask` 1 451, beide Lücke 1e-6. `depth_bid_size` 1 711 391, `depth_ask_size` 1 660 998, beide Lücke 1. Die Lücke aller Werte daneben steht ebenfalls.

Index darüber, Lücke 1 steht: `depth_version` 12 805 418. Vier Mittelstellen tragen ihn.

## Abnahme nach Schritt 34

Die Datei gegen die Latte gelegt. Die feste Mitte 0 auf den heutigen fünf Kanälen hält acht Stellen-Reihen und vier Buch-Reihen. `deal_trade_id` und `depth_version` brauchen eine Mittelstelle mehr, die Lücke ist 1 und steht. `ticker_amount24`, `ticker_hold_vol` und `ticker_high_24` darf man nicht auf die erste Lücke nageln. Nichts eingebaut.

## Schritt 35

Vor dem Lauf. Die Reihen, die eine Zahl bleiben, auf der Latte von Schritt 23. Dieselbe Farm, zwölf Stundenschnitte. Uhren, Buch und die Stellen-Reihen laufen nicht noch einmal. Nichts wird eingebaut.

Der Blick ist die eingebaute Regel, `parameters` und `apply`, auf allem, was bis zum Schnitt gedruckt ist. Der Fit sind die letzten fünf Minuten. Ist das Fenster leer und davor steht etwas, ist der Fit alles bis zum Stempel. Verschiedene `float32`-Blicke, sortiert. Schritt 23 nahm 2000 aus der Mitte, weil das Buch hunderttausende Werte hat. Diese Reihen sind kleiner. Gezählt wird jeder benachbarte verschiedene Blick. Frisches Netz, Saat 0, Bias aus Einsen, ein `look`, der Token der Reihe. Dieselbe Schwelle: der kleinste relative Schlüsselabstand mindestens 1e-3. Darunter ist der Schnitt durch.

Ein Schnitt ohne zwei verschiedene Blicke hat keinen Schritt. Das ist kein Bestehen und kein Bruch. Eine Reihe besteht, wenn jeder Schnitt mit einem Schritt die Schwelle hält. `funding_max_rate` und `funding_min_rate` bleiben leer, wenn keine endliche Zeile da ist.

Berichtet, nicht Latte: der Median des Abstands und der Name der Form.

### Ergebnis Schritt 35

Lauf `runs/table/schritt35.py`, Protokoll `runs/table/schritt35.txt`. Ende mit Code 0. Depth-Zeilen 3 177 278, wie Schritt 32.

Durch, auf jedem Schnitt mit einem Schritt: `deal_m` 0,327, `deal_o` 0,079, `deal_t` 1,52, `depth_flag` 0,251, `depth_order_count` 0,062. `funding_type` hat keinen Schritt. `funding_max_rate` und `funding_min_rate` leer.

Durchgefallen, kleinster Abstand: `deal` 6,05e-7, `fair` 6,48e-7, `ticker` 7,32e-7, `ticker_fair_price` 8,18e-7, `ticker_ask1` 1,44e-6, `ticker_bid1` 1,74e-6, `ticker_low_24` 6,46e-6, `ticker_rise_fall_value` 2,27e-5, `ticker_rise_fall_rate` 3,52e-5, `funding_next_settle_ms` 9,64e-8. Form der Preise `asinh2`. Je 9 bis 11 von 12 Schnitten unter 1e-3.

## Abnahme nach Schritt 35

Die Datei gegen die Latte gelegt. Zehn Reihen reißen die Schwelle von Schritt 23. Die Preise, die eine Zahl geblieben sind, liegen bei etwa 1e-6, rund tausendmal unter 1e-3. Das ist derselbe Bruch wie damals am Buch. Nichts eingebaut.
