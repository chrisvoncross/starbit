# Die Lesart-Schleife

Konzept. Kein Lauf. Gemessen ist nichts.

Das Ziel schreiben wir. Die Maschine sucht nur die Wende ab 200 ms. Auffällig ohne diese Fährte ist keine Beute. Eine Lesart, die niemand vorschlägt, riecht sie nicht.

Frei ist nur die Lesart. Der See wird nicht umgeschrieben. Das Ziel wird nicht verhandelt. Der kleine Schätzer sucht nicht mit.

## Der See

Jede Nachricht bleibt eine Nachricht, mit dem Augenblick `recv_ms`, in dem sie ankam. Nichts wird auf eine Kerze gerastert. Leere Millisekunden werden nicht gefüllt.

Erlaubte Ströme in der Lesart: Depth, Deal, Ticker, Fair, Index, Funding. `depth_top`, `depth_step` und `kline` bleiben draußen. Ein fremdes Symbol bleibt draußen, bis eine Insel auf dem eigenen Strom die Hürde schafft.

`t` ist der Augenblick, in dem die Zeile da ist. In die Zeile kommt nichts nach `t`.

## Das Ziel

Der Preis der nächsten bestätigten Wende. Die Bestätigung liegt mindestens 200 ms nach `t`. Die Gegenbewegung hält selbst mindestens 200 ms und läuft um das `q`-fache der Skala zurück, die am Anfang dieses Laufs eingefroren wurde. Länger als 200 ms ist frei. Eine Wende innenhalb von 200 ms wird übersprungen.

Die Skala ist die MAD der Tick-Abstände der Mitte vom Ursprung des Laufs bis zum Extrem einschließlich, mindestens ein Tick. `q` startet bei 2. Das ist ein Start aus der Zickzack-Forschung, keine Messung auf diesem See. Die späteren Stunden dürfen `q` nur verschieben, nachdem der Stand dort die mittlere Pinball-Zahl der Lernstunden schlägt. Gleichstand verschiebt `q` nicht. Der Schieber wird nicht gebaut.

200 ms ist eine erklärte Untergrenze, kein gemessenes Optimum. Sie wird nicht angehoben.

Der Schätzer nennt einen Preis: die Tick-Distanz dieser Wende von der Mitte bei `t`, in den Quantilen 0.1, 0.5 und 0.9. Eine Wende hat ein `y`. Schweigt das Tor an jedem Punkt dieser Wende, fällt die Stimme weg. Zwei Inseln werden getrennt gezählt. Die Quantile überkreuzen sich nicht. Die Prüfung benutzt das Quantil 0.5. Das Band wird berichtet. Es behält das Modell nicht allein.

Fills, Gebühren und „handelbar“ sind keine Punktzahl.

## Die Griffe

Die Griffe sind der Aktionsraum am Start. Der Programmsucher setzt Sätze aus diesen Griffen. Ein neuer Griff entsteht mit einem Körper. Die Faltung trägt den Griff in die Grammatik ein und schreibt die Abkürzung eines Satzes, der schon lief. Die Ausführung ersetzt die Abkürzung durch diesen Satz. Das Sprachmodell darf `body(series)` vorschlagen: hinein die Reihe bis `t`, heraus eine Zahl oder nichts. Ein frischer Prozess führt sie aus, bis die Zahl sie behält. Danach ist sie ein Griff. Ein Name ohne Körper entsteht nicht.

Ein Satz hat eine Tiefe von höchstens 4. Mit dem Mal-Griff ist das nur die Endlichkeit, kein gemessenes Optimum.

- Plus. Zwei Zahlen werden addiert. Verschachtelt deckt das mehr als zwei ab.
- Mal. Zwei Zahlen werden multipliziert.
- Abstand. Der Betrag der Differenz zweier Zahlen.
- Ruhendes Buch. Die liegenden Bids und Asks bis `t`, aus den Depth-Nachrichten nachgebaut. Eine Größe von null löscht nur diesen Preis. Die Mitte ist die Mitte aus bestem Bid und bestem Ask, sobald beide Seiten liegen.
- Relation. Differenz oder Verhältnis zweier Zahlen, die bei `t` schon bekannt sind. Ein Verhältnis durch null liefert keine Zahl.
- Zeit. Das Alter einer Nachricht bis `t`, oder welche von zwei Nachrichten zuerst da war. Nichts davon liegt nach `t`.
- Anzahl. Wie viele Werte einer Lesart seit einem Zeitpunkt bis `t` strikt über oder unter einem Wert lagen, der damals schon bekannt war. Das sagt, dass ein Extrem da ist. Es sagt nicht, wie weit es weg liegt.
- Summe. Die Summe der Werte einer Lesart seit einem Zeitpunkt bis `t`. Damit sind Volumen, gerichteter Fluss und die Summe der Schritte ausdrückbar.
- Extrem. Der höchste oder tiefste Wert einer Lesart seit einem Zeitpunkt bis `t`. Der Abstand dorthin ist ein Abstand zu diesem Wert. Der letzte Wert ist die Lesart selbst.
- Erster. Der erste Wert einer Lesart seit einem Zeitpunkt bis `t`. Zusammen mit Extrem und dem letzten Wert ist das eine Spanne, ohne eine Kerze zu rastern.
- Logarithmus. Der natürliche Logarithmus einer Zahl strikt über null. Null und darunter liefern keine Zahl. Ein fester Faktor ist kein Griff.
- Eine zusammengesetzte Lesart ist eine Reihe. An jedem Augenblick, an dem eine Seite neu ist, gilt die andere Seite mit ihrem letzten bekannten Wert. So ist „einer wird kleiner, der andere größer“ eine Reihe und nicht nur die letzte Zahl.
- Nicht. Aus null wird eins, aus jeder anderen Zahl wird null. Damit öffnet ein Tor auch bei „keins“ und bei „seitdem kam nichts“.
- Tor. Eine Bedingung aus Daten bis `t`. An jedem Punkt der Reihe gilt: ist die Bedingung eine Zahl ungleich null, gilt der andere Teil. Sonst liefert dieser Punkt nichts. Eine Summe hinter dem Tor zählt die stillen Punkte nicht. Das ganze Tor zählt als ein Blick. Ein Katalog von Lagen von Hand entsteht nicht.

Blätter sind Depth, Deal, Ticker, Fair, Index, Funding, und drei Blätter der eigenen Vergangenheit, die bei `t` schon feststehen: die letzte bestätigte Wende, der Ursprung des laufenden Laufs, die Skala dieses Laufs. Die Menge eines Stroms ist die andere Zahl derselben Zeile und hat dieselbe Tiefe. `deal` bleibt der Preis. `size(deal)` ist die Menge. Die Summe darüber ist das Volumen. Welche Zahl der Fluss ist, setzt die Prüfung. Nichts davon liegt nach `t`. Ein Satz darf das ruhende Buch als Bild lassen oder eine Zahl daraus bauen. Der kleine Schätzer sieht nur dieses Bild.

## Der Programmsucher

Der Programmsucher ist ein Transformer. Ein kausaler Decoder. Sein Vokabular ist die Grammatik. Die Maske lässt an jeder Stelle nur zu, was die Grammatik dort erlaubt. Breite, Tiefe und Lernrate bleiben offen. Die letzten Stunden wählen sie nicht. Klein gilt für den Fußsoldaten.

Die erste Spur schreibt der See. Ein Zug schreibt sie nicht.

Die Lernstunden werden vorgelegt. Eine Zeile sind die Nachrichten bis `t`, die in den Kontext passen. Gelesen werden die Blätter: die Zahl, die der Strom an dieser Stelle schon ist. Die Linie der Blätter ist die Quantilregression dieser Zahlen auf die Tick-Distanz der Wende, Pinball bei 0.5. Vorn wird sie angepasst, hinten wird der Rest gezählt. Der Rest eines Blattes ist der Rest dieser Linie ohne das Blatt.

Der erste Griff ist das Blatt, ohne das dieser Rest am stärksten wächst. Bei Gleichstand trägt kein einzelnes Blatt. Ab Tiefe 1 ist der Rest der Rest der Linie auf dem Bild dieses Satzes. Dieselbe Linie ist später die Bremse. Danach wird jede legale Lesart der Tiefe 1 einmal gemessen. Die Spur ist dieser Rest und diese Zahlen. Ein zusammengesetzter Satz wird dafür nicht gezogen.

Dieser Durchgang setzt niemanden auf eine Insel. Auf eine Insel kommt eine Lesart erst, wenn der Sucher sie setzt und der Check sie auf den mittleren Stunden zählt.

Danach liest der Decoder diese Spur. In ihr stehen der Satz, die Insel, die Zahl des Checks, behalten oder tot, und der Rest. Die Lage ist die der Spanne davor. Den Preis nennt er nicht. Die letzten Stunden öffnet er nicht.

Der nächste Griff ist das Maximum unter der Maske, gegeben die Spur. `ask` ist kein Ausgang des Kopfes. Einmal am fertigen Strahl liegt der höchste Logit eines getöteten Tokens strikt über dem höchsten legalen, und der nächste Zug ist `ask`. Gleichstand setzt den Satz. Der Block merkt sich den verworfenen Satz. Der Kandidat daraus ist der nächste Versuch. Der `ask`-Block ist kein Blick. Ein Fail bleibt in der Spur, mit seinem Rest, und lehrt den nächsten Griff. Ein Versuch ist eine Änderung oder ein Kind. Ein Kind hat zwei Eltern aus derselben Insel. Was widerlegt ist, kommt nicht wieder. Ein Zug neben das Maximum gibt es nicht.

Eine schlechte Zahl schaltet ihn nicht ab. Trainiert wird der ganze Decoder. LoRA gehört an den zweiten Mund, falls der später an geht.

Das Sprachmodell ist der Kreativkopf. Es ersetzt den Sucher nicht. Es liest einen Block, wenn der Sucher die Frage setzt, und darf daraus einen Kandidaten schreiben, bevor etwas überlebt. Behalten wird nur, wer die Zahl verbessert. Ein neuer Griff hat den Körper der Abkürzung oder den Körper der behaltenen Funktion. Ziel, Stunden und Check bleiben außen.

Im See stehen Nachrichten, keine Griffe. Ein Decoder ohne die Spur hat keine Aktion, die er aus den Bytes lesen kann. Vortrainierte Entscheidungsmodelle lesen geloggte Aktionen. Die hat dieser See nicht.

## Der Schätzer

Der Schätzer ist der Fußsoldat. Ein kleines kausales Netz. Die Größenlehre ist MBOFormer: zwei Blöcke, Breite 16, vier Köpfe, ein Token je Augenblick, wenige tausend Gewichte. Die Lehre ist die Größe und dass Nachrichten zählen, nicht Buch-Bilder.

Übernommen wird das Ziel nicht. MBOFormer klassifiziert hoch, runter, flach nach jedem zehnten Buch-Ereignis und benutzt sieben von Hand gebaute Kennzahlen. Das tun wir nicht. Die Uhr bleibt `recv_ms`. Die Zeile bleibt das Bild der Lesart.

Das Netz nennt den Preis der Wende aus diesem Bild. Es schlägt die nächste Lesart nicht vor.

Dieselbe Zeile trägt die Linie. Die Linie ist die Quantilregression des Bildes, Pinball bei 0.5, angepasst nur auf den Lernstunden. Sie erfindet kein Muster. Der Fußsoldat sagt den Rest voraus, den sie übrig lässt. Die Prüfung bleibt die Tick-Distanz. Schlägt er die Linie auf den späteren Stunden nicht, bleibt ihr Preis stehen.

Ein vortrainiertes Folgemodell ist kein Mund. Es ist ein zweiter Schätzer, Schalter aus. Sein Vortraining sieht die mittleren und die letzten Stunden nicht. Was es intern behält, darf eine Lesart für den kleinen Schätzer sein. Es ersetzt den Check nicht.

## Der Check

Die mittleren Stunden töten und behalten. Eine Stimme ist eine Wende eines Marktes, nicht jeder Augenblick vor ihr. Liegt die Bestätigung über dem Schnitt der Stunde, fällt der Augenblick aus.

Die dumme Linie ist der übliche Tick-Abstand der Wenden dieses Marktes in den Lernstunden. Die Zahl des Checks ist 1 minus der Pinball des Netzes bei 0.5 geteilt durch den Pinball dieser Linie. Über null schlägt die Linie. Die Linie kommt nur aus schon geschlossenen Lernspannen.

Die Hürde rechnet mit der Zahl der Blicke, die auf eine Insel wollen, auch der toten, und mit der Streuung derselben Lesart bei Wiederholung. Ein Blick ist eine Lesart, die auf eine Insel will. Ein Block, der den Sucher aus einem Fail lehrt, ist kein Blick und hebt die Hürde nicht. Ein Blick hat die Hürde null. Weniger als zwei Wiederholungen behalten nichts. Gleichstand behält nichts.

Die letzten Stunden werden einmal geöffnet und wählen nichts. Scheitert dieser Blick, ist der Stand tot. Ein neuer Schnitt wird vorher erklärt.

Der Fehler liegt in derselben Einheit wie die Stimme. Ein lauter Markt hat nicht mehr Stimmen als ein leiser. Die geloggte Trainings-Pinball über Symbole mit verschiedener Skala ist nicht die Zahl, die behält.

## Die Inseln

Die Zahl der Inseln und der Plätze steht fest, bevor jemand schaut. Sie wird nicht auf den letzten Stunden gesucht. Die Inseln bleiben verschieden.

Ein Kind ersetzt die schlechteste Lesart seiner Insel erst, nachdem der Check es gemessen hat. Eine Vermutung behält nichts. Tote Lesarten bleiben nur als Erinnerung des Suchers.

Nicht jeder kurze Lauf tötet. Einige Kandidaten bekommen sofort die volle Runde, damit ein langsamer Start nicht als Niederlage gilt.

## Die Grenze

Die Schleife erfindet ihr Ziel nicht. Die Wende, die 200 ms und die Stunden bleiben unser Rahmen. AIXI ist nicht baubar.

Ein Sprachmodell, das den See selbst liest, ist der falsche Mund. Der See hat keine Spaltennamen. Es sind hunderte Millionen Nachrichten.

Ein größeres Fußsoldaten-Netz ist nicht die Intelligenz. Es gewichtet nur, was die Lesart in die Zeile gelegt hat.

Suche plus Lernen unter einem Test, den die Suche nicht zum Wählen benutzt, ist die Form seit 2017. FunSearch und AlphaEvolve halten bei Datenaufgaben einen Test zurück. Ihre Prüfdaten sind stabil. Unsere Zahl ist verrauscht und wird wiederverwendet, deshalb steigt die Hürde mit den Blicken. Der Beitrag ist die Wende, eine Stimme je Wende und Markt, und diese Hürde.

## Der Weg

Der Code des ganzen Systems liegt, bevor der See einmal angefasst wird. Der erste Start schreibt nur die Spur: Blätter, Linie, Rest, jede legale Lesart der Tiefe 1 einmal. Der zweite Start setzt den Sucher und den Kreativkopf auf diese Spur. Die letzten Stunden sieht ein Stand einmal. Sie wählen nichts.

## Quellen

- FunSearch, Nature 2024: https://www.nature.com/articles/s41586-023-06924-6
- AlphaEvolve, arXiv 2506.13131: https://arxiv.org/abs/2506.13131
- Decision Transformer, arXiv 2106.01345: https://arxiv.org/abs/2106.01345
- Verrauschte Rückgabe, arXiv 2205.15967: https://arxiv.org/abs/2205.15967
- Decision-Pretrained Transformer, arXiv 2306.14892: https://arxiv.org/abs/2306.14892
- Future-conditioned Pretraining, arXiv 2305.16683: https://arxiv.org/abs/2305.16683
- Quantilregression, Koenker und Bassett, Econometrica 1978
- Transformer-gelenkte Programmsuche, GECCO 2025: https://doi.org/10.1145/3712255.3726761
- Symbolsuche, Transformer allein gegen Suche plus Bewertung, arXiv 2406.03585: https://arxiv.org/abs/2406.03585
- MBOFormer, arXiv 2610.02917: https://arxiv.org/abs/2610.02917
- ELATE, arXiv 2508.14667: https://arxiv.org/abs/2508.14667
- BOHB, arXiv 1807.01774: https://arxiv.org/abs/1807.01774
- Kohavi und John, 1997: https://ai.stanford.edu/~ronnyk/wrappersPrint.pdf
- Hyperband, Li et al., JMLR 2018
- Wiederholtes Prüfen: https://www.science.org/doi/10.1126/science.aaa9375 und https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf
- Überlappende Antworten und der Schnitt: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3104816
- AIXI, arXiv 1510.05572: https://arxiv.org/abs/1510.05572
- Self-Ask, arXiv 2210.03350: https://arxiv.org/abs/2210.03350
