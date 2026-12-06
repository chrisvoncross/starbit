# Design

Das Ziel ist eine Entscheidung, die eine Wende trifft, so genau es eine kleine Gruppe hergibt. Deckung des Bandes ist nicht das Ziel. Eine Wende ist das Extrem einer bestätigten Laufspanne auf einer Faltung, Hoch oder Tief, jede Größe.

Der Ingress liest. Er entscheidet nicht. Hier wird nicht trainiert. `starlabs` ist der vorige Schnitt und gehört nicht in diesen Lauf.

## 1. Die Zeile

Eine fertige Spanne mit dem Ziel „Wende“ ist immer wahr, denn jede Spanne endet an einem Extrem. Die Zeile ist ein Zeitpunkt, an dem das rechte Extrem noch nicht bestätigt ist.

Die Entscheidungsuhr ist ein festes Raster auf der Epoche mit dem Schritt `decide_ms`. Kein Zeitpunkt wird relativ zu einem Extrem gesetzt. Jeder Punkt der Uhr ist je Ziel-Faltung eine Zeile, sobald die Map links und rechts ein Extrem hat.

Die Spanne kommt aus der Map, in Laufreihenfolge. Die nächste Seite wechselt. Ein Extrem ist erst bestätigt, wenn der Bucket `recv_ms // fold_ms` schließt, dessen Schlusspreis den Gegenschritt zeigt. Dieser Zeitpunkt heißt `known_ms`. Vorher weiß nur die Map, dass der Druck ein Extrem war. Links steht deshalb das letzte Extrem, das an der Entscheidung bestätigt ist, rechts sein Nachfolger. Die Zeilen einer Spanne liegen in `[known_ms links, known_ms rechts)`. Ob eine Entscheidung dort liegt, ist an der Entscheidung bekannt.

`lead_ms` und `horizon_ms` stehen fest, bevor die erste Zahl existiert. `horizon_ms` ist länger als `lead_ms`. Die Restzeit ist `rechtes Extrem − Entscheidung`. Liegt sie in `[lead_ms, horizon_ms]`, ist die Zeile positiv. Liegt sie darüber, läuft der Weg weiter, die Zeile ist negativ. Liegt sie darunter, käme die Order zu spät, die Zeile ist negativ. Das gilt auch, wenn das rechte Extrem schon gedruckt, aber noch nicht bestätigt ist: die Restzeit ist dann null oder negativ. Diese Zeitpunkte entfallen nicht. An der Entscheidung ist die Restzeit unbekannt. Wer diese Zeitpunkte streicht, streicht Verfehlen aus dem Nenner der Trefferquote.

Merkmale und Beziehungen sehen nur Drucke mit `recv_ms` kleiner oder gleich der Entscheidung. Aus der Map lesen sie nur das linke Extrem: Zeit, Preis, Seite. Die Restzeit ist das Ziel und keine Spalte.

Die Dauer bleibt die des Marktes. Ein kurzer Weg wird nicht auf die Schrittzahl eines langen gezogen. Die Uhr im schon gedruckten Teil ist ein festes Raster in Millisekunden. Eine längere Spanne hat mehr Schritte. Ein stilles Intervall trägt den letzten Preis weiter, die Druckzahl darin ist null. Das ist keine Streckung.

## 2. Was durchsucht wird

Eine Familie in drei Gruppen, vollständig, bevor der Lauf beginnt. Der Auftrag nennt die Ziel-Faltungen und die Kanal-Faltungen als Listen. Daraus folgen die Spaltenzahl und die Kandidatenzahl, und beide stehen im Auftrag. Die Familie wächst nicht aus einer Lesezahl.

### Innerhalb der Faltung

Auf dem Präfix der Zeile, vom linken Extrem bis zur Entscheidung, nur die Ziel-Faltung und der feine Strom. Die Laufrichtung ist abwärts nach einem Hoch und aufwärts nach einem Tief. Sie kommt aus der Seite des linken Extrems, nicht aus dem Netto des Präfixes: das Netto kann null sein und das Vorzeichen wechseln.

| Name | Bekannt an der Entscheidung |
| --- | --- |
| `age_ms` | Entscheidung minus linkes Extrem |
| `n_prints` | Drucke im Präfix |
| `net_bps` | letzter Preis im Präfix gegen den Preis des linken Extrems |
| `against_share` | unter den Rasterschritten mit Vorzeichen der Anteil gegen die Laufrichtung |
| `adverse_bps` | größter Gegenlauf der Drucke im Präfix: nach einem Hoch der größte Anstieg über das laufende Tief, nach einem Tief der größte Rückgang unter das laufende Hoch |

`net_bps` liegt in Laufrichtung. Nach einem Hoch ist es der Rückgang seit dem Hoch, nach einem Tief der Anstieg seit dem Tief. Ein negativer Wert ist ein Gegenlauf. Das Vorzeichen der Seite steht nicht in der Spalte, sonst gewinnt die Regel „das war ein Abwärtslauf“, und die ist an der Entscheidung schon bekannt.

`against_share` fehlt, wenn kein Rasterschritt ein Vorzeichen hat. Stille Schritte zählen weder im Zähler noch im Nenner. Die Zeile entfällt nicht. Der Wert ist fehlend und die Regel, die ihn verlangt, feuert nicht.

### Über die Faltungen

Kanäle auf demselben Raster, jeder Wert am Rasterpunkt `t` nur aus Drucken bis `t`:

- der feine Strom, Änderung seit dem vorigen Rasterpunkt
- jede Kanal-Faltung, Änderung über ihre eigene Breite, endend bei `t`

Alle Kanäle sind Änderungen desselben Preises. Zwei Faltungen ähnlicher Breite teilen fast alle Drucke und korrelieren mechanisch nahe eins.

Paare sind ungeordnete Paare zweier Kanal-Faltungen und jedes Paar aus feinem Strom und einer Kanal-Faltung: bei `k` Kanal-Faltungen `k(k+1)/2` Paare. Die Map hat 90 Faltungen. Alle zu nehmen hieße 4095 Paare und 12 285 Paar-Spalten. Das ist ein zulässiger Auftrag. Je mehr Kandidaten, desto höher liegt die beste Trefferquote im Suchbereich auch ohne jede Beziehung. Die Lesezahl gilt danach für die eine gewählte Regel. Eine kurze Liste ist ein kleinerer Auftrag, keine Bedingung. Der Versatz der ersten Familie ist null. Für jedes Paar auf dem Präfix:

- Pearson, `scipy.stats.pearsonr(x, y).statistic`
- Spearman, `scipy.stats.spearmanr(x, y).statistic`
- Gegenlauf: unter den Rasterpunkten, an denen beide Kanäle ein Vorzeichen haben, der Anteil mit verschiedenem Vorzeichen

Beide Funktionen geben auch einen p-Wert zurück. Er wird nicht gelesen: er setzt unabhängige Punkte voraus, und überlappende Änderungen auf einem Raster sind das nicht. Ein konstanter Kanal ergibt `nan`, das ist fehlend. `pearsonr` hat kein `nan_policy`, und `spearmanr` gibt bei `nan` in der Voreinstellung `nan` zurück. Nicht finite Paarpunkte werden deshalb vor dem Aufruf entfernt.

Ein Paar mit weniger als `min_points` finiten Paarpunkten liefert keinen Wert. `min_points` steht im Auftrag und ist mindestens drei: bei zwei Punkten ist Pearson immer ±1. Bei drei unabhängigen Punkten liegt der Betrag noch in fast drei von zehn Fällen über 0,9, und eine Schwelle am Rand wählt dann kurze Präfixe. Die Regel, die einen fehlenden Wert verlangt, feuert nicht.

### Wert gegen die eigene Reihe

Je Kanal: der Wert am letzten Rasterpunkt gegen Median und MAD der Rasterpunkte davor. Der letzte Wert zählt in Median und MAD nicht mit. Bei kurzem Präfix verschiebt er sonst die Skala, an der er gemessen wird. Skala ist `1.4826 * MAD`. Die Konstante ist `1/Φ⁻¹(0,75)`. Sie macht die MAD nur unter Normalverteilung zur Standardabweichung und ändert keine Regel, weil eine Quantilschwelle gegen einen festen positiven Faktor invariant ist. MAD null heißt fehlend, nicht unendlich. Sie ist null, sobald mehr als die Hälfte der Werte gleich dem Median ist, auf dem feinen Strom also, wenn die Mehrzahl der Rasterschritte still ist. Weniger als `min_points` Rasterpunkte davor heißt ebenfalls fehlend. Kein gepasstes Anomalie-Modell.

## 3. Die Auswahl

Die Güte ist die Trefferquote in Zeilen: positive Feuer geteilt durch alle Feuer. Ein Feuer, dessen Extrem außerhalb des Horizonts liegt, ist ein Fehlschuss. Unter `min_hits` ist sie null. `min_hits` zählt verschiedene rechte Extrema, damit ein Häufchen Zeilen nicht gewinnt. Die Wendenzahlen stehen im Log und ordnen den Sieger nicht. WRAcc ist nicht die Güte. WRAcc ist in [pysubgroup](https://github.com/flemmerich/pysubgroup) 2.0.0 `StandardQF` mit `a = 1`, also `(n_sg / n) ** a * (p_sg - p)`, und belohnt große Gruppen.

Tiefe eins. Jede Spalte, jede Schwelle aus den Quantilen, die vor dem Lauf feststehen. Die Schwellenwerte werden nur aus den finiten Werten des Suchbereichs gerechnet und als Zahlen eingefroren. Im Lesebereich wird kein Quantil neu gerechnet. Je Schwelle `s` zwei Regeln: `x <= s` und `x > s`. Gewonnen hat die Regel mit der höchsten Trefferquote, dann der höheren Trefferzahl, dann dem früheren Regelnamen aus Spalte, Seite und Quantil. Gleichstand bricht der Name, nicht ein zweiter Blick. Erreicht keine Regel `min_hits`, gibt es keinen Sieger und kein Lesen.

Die Trefferquote des Siegers im Suchbereich ist ein Maximum über alle Kandidaten und liegt deshalb zu hoch. Sie ist keine Schätzung. Die gewonnene Regel wird einmal auf dem Lesebereich gezählt. Der Lesebereich hat die Regel nicht gewählt, also gilt diese Zahl für genau diese Regel, ohne Korrektur. Sie ändert keine Schwelle, keine Spalte und keine Familie. Danach ist der Lesebereich verbraucht.

Tiefe zwei, ein Versatz größer null und eine nichtlineare Abhängigkeit sind eigene Aufträge. Sie stehen unten. Sie laufen nicht in demselben Pass.

Ein Lerner auf denselben Spalten ist kein zweiter Auftrag dieser Fassung. Sein Verlust zählt alle Zeilen und nicht die Trefferquote einer kleinen Gruppe. Die lesbare Regel ist die Auswahl.

## 4. Die Bereiche

Discover und Read sind halboffen auf der Entscheidungsuhr und überlappen sich nicht. Read liegt nach Discover. Was in keinem von beiden liegt, wird nicht gelesen und steht in keinem Log.

Jede Zeile hängt an einem Stück des Bandes. Es beginnt am frühesten Druck, den die Zeile liest: am Anfang des linken Laufs oder an `left_ms` minus der breitesten Kanalbreite, je nachdem, was früher liegt. Es endet an `known_ms` des rechten Extrems, denn erst dort steht das Etikett fest. Eine negative Zeile reicht damit weiter als `horizon_ms`. Ein fester Abstand von `horizon_ms` trennt die Bereiche nicht.

Das Embargo: eine Lese-Zeile bleibt nur, wenn ihr Stück später beginnt als das späteste Ende einer Such-Zeile plus `embargo_ms`, über alle Faltungen. `embargo_ms` steht im Auftrag und ist nicht negativ. Die Bedingung liest von der Lese-Zeile nur den Anfang, nicht ihr Etikett. Ohne sie zählt die Lesezahl Wenden mit, an denen die Regel gewählt wurde, und Präfixe, die Drucke eines Such-Etiketts enthalten.

## 5. Das Log

Das Suchlog sieht nur den Suchbereich. Je Spalte der Familie: ob sie konstant oder leer war, die beste Schwelle mit Seite, Feuern, Treffer, getroffene Wenden, Verfehlen, Trefferquote. Dazu die gewählte Regel und die Zahl der Kandidaten, die liefen. Es nennt keine Spalte, die nicht in der Familie stand.

Das Leselog ist eine Zeile: Feuern, Treffer, getroffene Wenden, Trefferquote, Basisrate, die Zahl der Kandidaten, gegen die diese Regel gewonnen hat. Die Basisrate ist die Positivenrate der Lesezeilen, auf denen die Spalte der Regel einen Wert hat. Bleibt die Regel dort unter `min_hits`, ist die Lesezahl kein Ergebnis. Das Leselog schlägt keine Spalte vor.

Ein nächster Auftrag wird geschrieben, bevor er läuft. Aus dem Suchlog darf er Spalten der Familie streichen, die konstant oder leer waren. Neue Spalten kommen aus keinem Log. Sie sind einer der Aufträge in Abschnitt 6. Aus dem Leselog übernimmt er nichts, und ein gelesener Bereich wird nicht noch einmal Lesebereich. Die Wahl des besten unter mehreren gelesenen Aufträgen ist wieder eine Suche und braucht ein eigenes Lesen.

## 6. Was die erste Familie nicht sieht

Einen Versatz. Einen Knick, der nicht im Gegenlauf-Anteil liegt. Drei Kanäle zugleich. Eine Form, die nur als ganze ungleiche Spanne ähnlich ist.

Dafür sind die späteren Aufträge da, jeder mit eigener Liste und eigenem, ungelesenem Lesebereich:

- Versatz. Festgelegte Lags in Rasterschritten. `statsmodels.tsa.stattools.ccf(x, y)` wählt keinen Lag. Es gibt ein Feld zurück: Index `k` ist die Korrelation von `x[t+k]` mit `y[t]`, nur `k >= 0`. Der Auftrag liest feste Indizes. Für die andere Richtung werden die Argumente getauscht. Das Maximum über die Lags ist eine zweite Suche in jeder Zeile.
- Tiefe zwei. Konjunktion zweier Schwellen aus der ersten Familie. Dieselbe Güte, eine neue Suche, ein neues Lesen. Erst hier lohnt ein Suchalgorithmus: pysubgroup 2.0.0 mit `LiftQF`, das ist `StandardQF` mit `a = 0` und ordnet wie die Trefferquote, und mit den Schwellen als feste `Condition`. `MinPositivesFilter` zählt Zeilen, nicht Wenden. `generate_conditions` rechnet eigene Schwellen und `holdout_split` teilt zufällig. Beide werden nicht benutzt.
- Nichtlinear. Distanzkorrelation mit Versatz null, `dcor.distance_correlation(x, y)`. Die Funktion gibt nur die Statistik zurück. Bei kurzem Präfix liegt sie zu hoch, `dcor.u_distance_correlation_sqr` ist die korrigierte Fassung. Ein p-Wert wird nicht gelesen. `dcor.independence.distance_covariance_test` permutiert die Punkte frei, und autokorrelierte Punkte sind nicht austauschbar. In der Voreinstellung `num_resamples=0` permutiert es gar nicht und gibt p gleich eins zurück. Die Auswahl bleibt die Trefferquote.

`statsmodels.stats.multitest` gehört nicht in dieses Protokoll. Es korrigiert ein Feld von p-Werten. Die Suche erzeugt keine, und ein Binomial-p-Wert je Regel wäre falsch, weil Zeilen derselben Spanne nicht unabhängig sind. Das Lesen ist ein einziger Test. Die Kandidatenzahl steht im Leselog, weil sie sagt, wie weit die Suchzahl über der Lesezahl liegen kann. Sie korrigiert die Lesezahl nicht.

## 7. Was nicht verwendet wird

STUMPY vergleicht Teilfolgen einer festen Fensterlänge `m`. Die Spannen sind ungleich lang. Eine gemeinsame Schrittzahl schreibt die Dauer um.

TEASER und ProbabilityThresholdEarlyClassifier in aeon passen je Klassifikationspunkt einen Klassifikator. Die Punkte sind feste Indizes einer gemeinsamen Serienlänge, und beide Schätzer nehmen keine ungleiche Länge. Früh heißt hier nur: die Restzeit ist mindestens die Lead. Der Code ruft aeon nicht auf.

`hyppo.time_series.DcorrX` wird nicht verwendet. Mit `max_lag=0` ist `statistic` dieselbe Zahl wie `dcor.u_distance_correlation_sqr`. `test` rechnet immer einen p-Wert, in der Voreinstellung aus 1000 Block-Permutationen. Der gilt asymptotisch für stationäre, schwach abhängige Reihen. Ein kurzes Präfix aus überlappenden Änderungen ist keine.

pysubgroup läuft in der ersten Fassung nicht. Tiefe eins über eine feste Liste ist eine Schleife über Spalten und Schwellen mit der Güte aus `group`.
