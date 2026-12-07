# Fähigkeiten

Ein Indikator ist kein Griff. Ein Indikator ist ein Satz. Die Karte ist, was ein Satz aus den Griffen hinschreiben kann. Sie ist kein Katalog benannter Indikatoren.

Die Blätter sind `depth`, `deal`, `ticker`, `fair`, `index`, `funding`, `turn`, `origin`, `scale`. `book` ist die Mitte aus liegendem Bid und Ask. `size` ist die Menge derselben Zeile. Hoch und Tief sind `extreme` auf dem Blatt, das der Satz nennt. Der erste Wert seit einer Uhr ist `first`. Nichts davon ist eine Kerze.

Ein Satz hat höchstens Tiefe 4. Die Zahl in `factor`, `shift`, `recur` und `step` ist Text im Satz. Sie ist kein Token. Der Strahl setzt sie nicht. Der erste Start zählt Blätter und Tiefe 1. `root`, `hold` und `latch` sind dabei. Die Griffe mit einer geschriebenen Zahl sind es nicht.

## Griffe

| Griff | Satz | Was er tut |
| --- | --- | --- |
| `plus` | zwei Sätze | addiert |
| `product` | zwei Sätze | multipliziert. Ein Satz mit sich selbst ist das Quadrat |
| `distance` | zwei Sätze | Betrag der Differenz. Abstand zu `factor` mit null ist der Betrag |
| `relation` | zwei Sätze, `difference` oder `ratio` | Differenz oder Verhältnis. Verhältnis durch null liefert nichts |
| `log` | ein Satz | natürlicher Logarithmus, nur über null |
| `root` | ein Satz | Wurzel, nur ab null |
| `factor` | ein Satz und eine Zahl | multipliziert die Reihe mit der Zahl |
| `not` | ein Satz | aus null wird eins, sonst null |
| `gate` | zwei Sätze | der zweite gilt nur, wo der erste ungleich null ist |
| `time` | ein Satz, oder zwei | Alter bis `t`, oder welche Nachricht zuerst da war |
| `sum` | ein Satz und eine Uhr | Summe seit dieser Uhr |
| `count` | ein Satz, `above` oder `below`, eine Uhr | wie viele Punkte seit der Uhr strikt darüber oder darunter lagen |
| `extreme` | ein Satz, `above` oder `below`, eine Uhr | höchstes oder tiefstes seit der Uhr |
| `first` | ein Satz und eine Uhr | erster Wert seit der Uhr |
| `shift` | ein Satz und eine ganze Zahl ab 1 | Wert so viele Punkte der eigenen Reihe zurück. Zu wenig Punkte liefern nichts |
| `recur` | ein Satz und eine Zahl `a` | `a * jetzt + (1 - a) * vorher`. Der erste Punkt ist der Wert selbst |
| `hold` | ein Satz, `above` oder `below` | behält die letzte Antwort. Ersetzt sie nur, wenn der neue Wert strikt auf dieser Seite der gespeicherten liegt |
| `latch` | zwei Sätze | der erste schaltet an, der zweite aus. Feuern beide, gewinnt aus. An ist eins, Aus ist null. Anfang ist aus |
| `step` | zwei Sätze und drei Zahlen | startet bei der ersten Zahl, addiert die zweite bis zur dritten, wenn der erste Satz feuert, und fällt auf den Start zurück, wenn der zweite feuert. Feuern beide, gewinnt der Reset |
| `book` | nichts | Mitte des liegenden Buchs |
| `size` | ein Blatt | Menge dieser Zeile |

`not` ist kein Betrag und kein Vorzeichen. `time` ist kein vorheriger Wert.

## Was damit ein Satz ist

Fenster, Grundrechenarten, `log`, `root` und eine geschriebene Zahl: Stochastic, Williams %R, Donchian, SMA, die Ichimoku-Mitten, Bollinger, CCI, VWAP, die Garman-Form. Die Ichimoku-Wolke ist `shift`, später gelesen, kein Wert aus der Zukunft.

`recur` mit einer festen Zahl: EMA, MACD, das Wilder-Glätten in RSI.

`hold` und `latch`: das Band, das nur enger wird, und die Seite, die bis zum Wechsel liegen bleibt. Zusammen sind das Supertrend. `step`: der Faktor, der bei einem neuen Extrem wächst und beim Wechsel auf den Start fällt. Das ist SAR.

Dieselben Sätze dürfen `book` und `size` lesen. Ein Kerzensatz wird dadurch kein Buchsatz. Dafür muss der Satz diese Blätter nennen.

Ein Feuer ist ein Punkt der Reihe, dessen Wert ungleich null ist. Ein Punkt mit dem Wert null feuert nicht. Wo kein Punkt liegt, bleibt der Zustand.

## Der Strom

Eine Reihe steht einmal, spaltenweise: Zeitpunkt, Wert, Menge. `at` nennt die Zahl eines Satzes zu einem Zeitpunkt und liest keine spätere Zeile. `ingest` hängt einen Strom einmal an. `sum`, `extreme`, `count` und `first` brauchen diese Punkte, weil eine Uhr den Anfang abschneiden kann. Der See selbst wird dabei nicht gelesen.
