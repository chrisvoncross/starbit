# Die Lesart-Schleife

Konzept. Kein Lauf. Gemessen ist nichts.

Das Ziel schreiben wir. Die Maschine sucht nur die Wende ab 200 ms. Auffällig ohne diese Fährte ist keine Beute. Eine Lesart, die niemand vorschlägt, riecht sie nicht.

Frei ist nur die Lesart. Der See wird nicht umgeschrieben. Das Ziel wird nicht verhandelt. Der kleine Schätzer sucht nicht mit.

## Der See

Jede Nachricht bleibt eine Nachricht, mit dem Augenblick `recv_ms`, in dem sie ankam. Nichts wird auf eine Kerze gerastert. Leere Millisekunden werden nicht gefüllt.

Erlaubte Ströme in der Lesart: Depth, Deal, Ticker, Fair, Index, Funding. `depth_top`, `depth_step` und `kline` bleiben draußen. Ein fremdes Symbol bleibt draußen, bis eine Insel auf dem eigenen Strom die Hürde schafft.

`t` ist der Augenblick, in dem die Zeile da ist. In die Zeile kommt nichts nach `t`.

`at` liest die Zahl eines Satzes aus einer spaltenweisen Reihe, Zeitpunkt, Wert und Menge, nur das eine Symbol, und keine Zeile nach diesem Zeitpunkt. `ingest` hängt einen Strom einmal an und lässt die Nachrichten fallen. `read` baut für ein kleines Log weiter die Zeilen und `write` legt sie einmal auf diese Reihe. Der See wird davon nicht gelesen.

## Das Ziel

Bei `t` liegen nur Nachrichten bis `t`. Eine Marke nennt drei Preise, Entry, Stop und Exit. Jeder Slot ist eine Lesart eines Preises. Menge, Funding, Turn und Scale sind keine Preise und kein Slot. Die Marke ist das Tripel, nicht ein Griff, der aus drei Zahlen eine macht. Der Exit liegt jenseits des Entry, der Stop dahinter.

Eine Wende ist der Druck, der das Hoch oder Tief setzt und danach mindestens 200 ms die andere Richtung hält. Die Größe ist egal. Eine Gegenbewegung, die selbst kürzer als 200 ms ist, ist keine Stimme. 200 ms ist die Untergrenze, kein Optimum. Sie wird nicht angehoben. Welche Wende genommen wird, bleibt frei.

Treffer: die drei Preise standen mindestens 200 ms vor diesem Druck. Danach geht der Preis strikt durch den Entry und durch den Exit und nicht durch den Stop, und die andere Richtung hält mindestens 200 ms.

Schweigt eine Lesart, gibt es keine Stimme. Sitzenbleiben ist kein Fehler. Größe, Auslassen und Hebel bleiben draußen. Fills, Gebühren und „handelbar“ sind keine Punktzahl.

Die Folge ist ein Zuschlag über den einzelnen Lagen. Der Exit, den eine Feuer bei ihrem `t` genannt hat, ist der Entry, den die nächste Feuer bei ihrem `t` nennt. Der Stop der neuen Lage ist die vorige Linie, der Entry der früheren Feuer. Eine fehlende Wende bricht die Folge nicht, weil nur Feuer verkettet werden. Die spätere Marke schreibt den früheren Preis nicht um.

Gezählt wird einmal auf der Hälfte, die die Marke nicht gewählt hat. Dieselbe Hälfte zeichnet die Linien nicht und zählt sie nicht. Die Zahl, die behält, ist die Trefferquote der Feuer. Die Folge hebt dieselbe Marke auf der Insel, sie ersetzt die Quote nicht.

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
- Logarithmus. Der natürliche Logarithmus einer Zahl strikt über null. Null und darunter liefern keine Zahl.
- Wurzel. Die Wurzel einer Zahl ab null. Darunter liefert der Punkt keine Zahl.
- Faktor. Ein Satz mal eine Zahl, die im Satz steht. Der Strahl setzt diese Zahl nicht.
- Verschiebung. Der Wert so viele Punkte der eigenen Reihe zurück, wie die Zahl sagt. Nichts davon liegt nach `t`.
- Wiederkehr. Der aktuelle Wert gemischt mit dem vorherigen, `a * jetzt + (1 - a) * vorher`. `a` steht im Satz. Der erste Punkt ist der Wert selbst.
- Halt. Die letzte Antwort bleibt. Der neue Wert ersetzt sie nur, wenn er strikt unter oder über der gespeicherten liegt, je nach `below` oder `above`.
- Riegel. Ein Satz schaltet an, ein anderer aus. Feuern beide, gewinnt das Aus. Dazwischen bleibt der Zustand. An ist eins, Aus ist null. Der Anfang ist aus.
- Schritt. Eine gespeicherte Zahl startet beim ersten geschriebenen Wert, addiert den zweiten bis zum dritten, wenn der erste Satz feuert, und fällt auf den Start zurück, wenn der zweite Satz feuert. Feuern beide, gewinnt der Reset. Die drei Zahlen setzt der Strahl nicht.
- Eine zusammengesetzte Lesart ist eine Reihe. An jedem Augenblick, an dem eine Seite neu ist, gilt die andere Seite mit ihrem letzten bekannten Wert. So ist „einer wird kleiner, der andere größer“ eine Reihe und nicht nur die letzte Zahl.
- Nicht. Aus null wird eins, aus jeder anderen Zahl wird null. Damit öffnet ein Tor auch bei „keins“ und bei „seitdem kam nichts“.
- Tor. Eine Bedingung aus Daten bis `t`. An jedem Punkt der Reihe gilt: ist die Bedingung eine Zahl ungleich null, gilt der andere Teil. Sonst liefert dieser Punkt nichts. Eine Summe hinter dem Tor zählt die stillen Punkte nicht. Das ganze Tor zählt als ein Blick. Ein Katalog von Lagen von Hand entsteht nicht.

Blätter sind Depth, Deal, Ticker, Fair, Index, Funding, und drei Blätter der eigenen Vergangenheit, die bei `t` schon feststehen: die letzte bestätigte Wende, der Ursprung des laufenden Laufs, die Skala dieses Laufs. Die Menge eines Stroms ist die andere Zahl derselben Zeile und hat dieselbe Tiefe. `deal` bleibt der Preis. `size(deal)` ist die Menge. Die Summe darüber ist das Volumen. Welche Zahl der Fluss ist, setzt die Prüfung. Nichts davon liegt nach `t`. Ein Satz darf das ruhende Buch als Bild lassen oder eine Zahl daraus bauen. Der kleine Schätzer sieht nur dieses Bild.

## Der Programmsucher

Der Programmsucher ist ein Transformer. Ein kausaler Decoder. Sein Vokabular ist die Grammatik. Die Maske lässt an jeder Stelle nur zu, was die Grammatik dort erlaubt. Breite, Tiefe und Lernrate bleiben offen. Die letzten Stunden wählen sie nicht. Klein gilt für den Fußsoldaten.

Die erste Spur schreibt der See. Ein Zug schreibt sie nicht.

Die Lernstunden werden vorgelegt. Eine Zeile sind die Nachrichten bis `t`, die in den Kontext passen. Gelesen werden die Blätter: die Zahl, die der Strom an dieser Stelle schon ist. Der erste Check ist die Trefferregel auf den Wendungen. Das Menü sind die Tripel aus den Blättern. Vorn wird gesucht. Die Quote, die behalten werden kann, entsteht in den mittleren Stunden. Die größte Quote der Suche ist kein Ergebnis. Die Linie der Blätter ist die Quantilregression dieser Zahlen auf den Fehlschlag der drei Preise, Pinball bei 0.5. Ein Fehlschlag ist eins, ein Treffer ist null. Sie wird angepasst, nachdem eine Marke auf der anderen Hälfte behalten wurde. Der Rest eines Blattes ist der Rest dieser Linie ohne das Blatt.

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

Das Netz nennt keinen Entry, keinen Stop und keinen Exit. Es schlägt die nächste Lesart nicht vor. Die drei Preise kommen aus den drei Lesarten.

Dieselbe Zeile trägt die Linie. Die Linie ist die Quantilregression des Bildes, angepasst nur auf den Lernstunden. Sie erfindet kein Muster. Der Fußsoldat sagt den Rest voraus, den sie übrig lässt. Die Prüfung ist die Trefferquote der Feuer. Schlägt er die Linie auf den späteren Stunden nicht, bleibt ihr Preis stehen. Ihr Preis ist nicht die Marke.

Ein vortrainiertes Folgemodell ist kein Mund. Es ist ein zweiter Schätzer, Schalter aus. Sein Vortraining sieht die mittleren und die letzten Stunden nicht. Was es intern behält, darf eine Lesart für den kleinen Schätzer sein. Es ersetzt den Check nicht.

## Der Check

Die mittleren Stunden töten und behalten. Eine Stimme ist eine Wende eines Marktes, nicht jeder Augenblick vor ihr. Liegt die Bestätigung über dem Schnitt der Stunde, fällt der Augenblick aus.

Die Zahl des Checks ist die Trefferquote der Feuer auf den mittleren Stunden. Sitzenbleiben steht nicht im Nenner. Die Quote kommt nur aus Stunden, die die Marke nicht gewählt haben.

Die Hürde rechnet mit der Zahl der Blicke, die auf eine Insel wollen, auch der toten, und mit der Streuung derselben Lesart bei Wiederholung. Ein Blick ist eine Lesart, die auf eine Insel will. Ein Block, der den Sucher aus einem Fail lehrt, ist kein Blick und hebt die Hürde nicht. Ein Blick hat die Hürde null. Weniger als zwei Wiederholungen behalten nichts. Gleichstand behält nichts.

Die letzten Stunden werden einmal geöffnet und wählen nichts. Scheitert dieser Blick, ist der Stand tot. Ein neuer Schnitt wird vorher erklärt.

Der Fehler liegt in derselben Einheit wie die Stimme. Ein lauter Markt hat nicht mehr Stimmen als ein leiser. Eine geloggte Distanz über Symbole mit verschiedener Skala ist nicht die Zahl, die behält.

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
