# Architecture

Die Zeile, die Familie und die eine Lesung. Kein Lauf ist in diesem Dokument ausgeführt. Kein Modul unter `span`, `group` oder `early` rechnet die Familie schon. Sie halten einen Teil des Vertrags: die Restzeit ist keine Spalte, die Güte ist die Trefferquote, früh heißt die Lead. Was ihnen fehlt, steht unter Stand.

```
ingress          liest ein Fenster, entscheidet nicht
map              Extrema der Faltungen, schon erzeugt, nicht dieser Lauf
span             eine Entscheidung auf einer Vorwärtsspanne
prefix           Raster auf dem Präfix, letzte Preise nur bis zur Entscheidung
family           die festgelegten Spalten, fehlend statt erfunden
select           Tiefe eins auf dem Suchbereich, ein Sieger
read             eine Zählung auf dem Lesebereich nach dem Embargo
log              Suchlog und Leselog, getrennt
```

`starlabs` hat die Map erzeugt und hängt sonst nicht an dieser Kette.

## Module

Ein Modul ist ein Paket unter `polaris/`. Was es noch nicht gibt, ist unten als fehlend markiert. Ein Lauf legt kein Modul an, um eine Spalte nachzuschieben.

| Modul | Stand | Tut |
| --- | --- | --- |
| `ingress` | da | ein Fenster, Stücke, keine Kerze, keine Gebühr |
| `span` | da | `decide`: Lead, Horizont, Präfix, `positive` |
| `early` | da | `remain_ms >= lead_ms`, kein Schätzer |
| `group` | da | Trefferquote, `min_hits`, getrennte Bereiche |
| `prefix` | fehlt | Uhr, `known_ms`, Raster und Kanäle bis zur Entscheidung |
| `family` | fehlt | die Spalten aus Design, Abschnitt 2 |
| `select` | fehlt | Schwellen aus dem Suchbereich, zwei Regeln je Schwelle, ein Sieger |
| `read` | fehlt | Embargo, eine Zählung |
| `log` | fehlt | zwei Dateien |

`span.COLUMNS` sind `age_ms`, `n_prints`, `path_bps`. `path_bps` ist `net_bps`. `against_share` und `adverse_bps` sind noch nicht am Vertrag. Sie kommen mit `family`, nicht durch eine still erweiterte Konstante in `span`.

## Daten

Die Map liegt unter `polaris/docs/maps/`. Die Extrema-Tabelle hat je Wende eine Zeile, darunter `fold_ms`, `extreme_ms`, `price`, `side`, `run_start_ms`, `run_end_ms`. Eine Spanne sind zwei aufeinanderfolgende Wenden derselben Faltung. Die Drucke sind `recv_ms` und Preis. Buch und Stückzahl sind nicht dabei.

`known_ms` steht nicht in der Map. Es ist `(t1 // fold_ms + 1) * fold_ms`, und `t1` ist der erste Druck nach `run_end_ms` des Laufs. Hat der Nachfolger schon vor `known_ms` des linken Extrems gedruckt, sind alle Zeilen der Spanne negativ.

Entscheidungen liegen auf Vielfachen von `decide_ms`. `decide_ms` ist ein Vielfaches von `grid_ms`. Beide stehen vor dem Lauf fest.

`prefix` baut je Entscheidung ein Raster auf Vielfachen von `grid_ms`. Der erste Schritt ist der erste Rasterpunkt `>= left_ms`, der letzte ist der letzte Rasterpunkt `<= decision_ms`. Der Preis an einem Rasterpunkt ist der letzte Druck mit `recv_ms` kleiner oder gleich diesem Punkt. Ein Faltungskanal an `t` ist die Änderung des Preises über die Breite der Faltung, endend bei `t`, beide Preise `<= t`. Gibt es keinen Druck bis `t` minus Breite, ist der Wert fehlend.

Die Kanäle einer Entscheidung haben dieselbe Länge. Zwei Entscheidungen müssen das nicht. Nichts wird auf eine feste Schrittzahl gezogen.

## Familie

`family` erhält das Präfix und schreibt ein Dict. Schlüssel sind stabil: `within:<fold>:<name>`, `pair:<a>:<b>:pearson`, `pair:<a>:<b>:spearman`, `pair:<a>:<b>:against`, `level:<channel>:robust_z`. `a` und `b` sind sortiert, damit ein Paar einen Namen hat.

Bei `z` Ziel-Faltungen und `k` Kanal-Faltungen sind es `5z + 3·k(k+1)/2 + (k+1)` Spalten, und je Spalte und Quantil zwei Regeln. Eine Ziel-Faltung und vier Kanal-Faltungen ergeben 40 Spalten.

Pearson und Spearman kommen aus `scipy.stats`. Gelesen wird `.statistic`. `numpy` hat `np.median` und `np.quantile`, aber keine MAD. Die MAD ist `np.median(np.abs(x - np.median(x)))`. `scipy.stats.median_abs_deviation(x, scale="normal")` gibt denselben Wert schon mit 1.4826 skaliert. Fehlend bleibt fehlend. Kein Auffüllen mit null.

Die erste Familie hat Versatz null. `statsmodels.tsa.stattools.ccf` ist der Versatz-Auftrag, mit festen Indizes des zurückgegebenen Felds. `dcor` ist der nichtlineare Auftrag, nur die Statistik. `pysubgroup` ist Tiefe zwei. Keiner dieser Importe existiert in der ersten Familie.

## Auswahl und Lesen

`select` sieht die Zeilen des Suchbereichs und die Spalten der Familie. Quantile sind ein festes Tupel, im Auftrag genannt. Die Schwellenwerte rechnet `np.quantile` mit der Voreinstellung `method="linear"` aus den finiten Werten des Suchbereichs. Je Spalte und je Schwelle `s` zwei Regeln, `x <= s` und `x > s`. Eine Spalte mit weniger finiten Suchzeilen als `min_hits` läuft nicht.

`group.precision` ist Trefferzeilen durch Feuerzeilen, oder null unter `min_hits`. `min_hits` zählt verschiedene `right_ms`. Der Sieger ist eindeutig: diese Trefferquote, dann die Zahl der getroffenen Wenden, dann der Regelname.

Jede Zeile hat `lo` und `hi`. `lo` ist das frühere von `run_start_ms` des linken Laufs und `left_ms` minus der breitesten Kanalbreite. `hi` ist `known_ms` des rechten Extrems. `E` ist das größte `hi` der Such-Zeilen. `read` behält eine Lese-Zeile nur, wenn `lo > E + embargo_ms`. Danach zählt es die eine Regel mit dem eingefrorenen Schwellenwert. Die Basisrate ist die Positivenrate der behaltenen Lesezeilen, auf denen die Spalte der Regel einen Wert hat, nicht die des Suchbereichs.

## Log

```
docs/runs/span/<utc>/discover.txt
docs/runs/span/<utc>/read.txt
```

`discover.txt` enthält keine Lesezeile und kein `positive` einer Lesezeile. `read.txt` enthält die eine Zählung und die Kandidatenzahl. Es enthält keine zweitbeste Regel und keinen Vorschlag für eine neue Spalte.

Der Auftrag, der als Nächstes geschrieben wird, nennt seine Familie, seine Quantile, seine Bereiche und sein Embargo, bevor er läuft. Er zeigt auf das Suchlog nur für Spalten, die dort konstant oder leer waren. Er zeigt nicht auf das Leselog. Sein Lesebereich ist noch nicht gelesen.

## Was ein Auftrag festschreibt

Bevor die erste Zahl existiert, stehen in der Auftragsdatei: die Ziel-Faltungen und die Kanal-Faltungen als Listen, `grid_ms`, `decide_ms`, `lead_ms`, `horizon_ms`, `min_hits`, `min_points`, die Quantile, der Suchbereich, der Lesebereich, `embargo_ms`, der Name der Familie, die Spaltenzahl und die Kandidatenzahl. Fehlt einer davon, läuft der Auftrag nicht.

## Bibliotheken

Geprüft am 5. Dezember 2026 gegen die veröffentlichten Quellen: scipy 1.18.1, numpy 2.5, statsmodels 0.15.0, dcor 0.7, pysubgroup 2.0.0 (auf PyPI seit dem 8. November 2026), hyppo 0.5.2, aeon 1.6.0, stumpy 1.14.1. In `polaris/pyproject.toml` steht davon keine.

| Bibliothek | Auftrag | Wofür nicht |
| --- | --- | --- |
| `numpy` | Raster, Median, Quantile, MAD aus zwei Medianen | eine neue Distanz |
| `scipy.stats` | `pearsonr`, `spearmanr`, nur `.statistic` | der p-Wert, ein Test, der die Lesezahl korrigiert |
| `statsmodels.tsa.stattools.ccf` | später, feste Indizes ab Lag null | das Maximum über die Lags, das Band aus `alpha` |
| `dcor` | später, Versatz null, nur die Statistik | `distance_covariance_test`, freie Permutation |
| `pysubgroup` 2.0.0 | später, Tiefe zwei, `LiftQF` und feste `Condition` | `WRAccQF`, `generate_conditions`, `holdout_split` |
| `hyppo.time_series.DcorrX` | nicht | bei Versatz null dieselbe Zahl wie `dcor.u_distance_correlation_sqr`, dazu `opt_lag` und Block-Permutation |
| aeon, TEASER, ProbabilityThresholdEarlyClassifier | nicht | gleiche Länge, gepasster Klassifikator |
| STUMPY | nicht | feste Fensterlänge, nächster Nachbar |
| `statsmodels.stats.multitest` | nicht | es gibt kein Feld von p-Werten |

## Stand der vorhandenen Module

`decide` lehnt eine Entscheidung ab, die nicht streng zwischen `left_ms` und `right_ms` liegt, deren Horizont die Lead nicht überdauert, deren Extrem in der Lead liegt, die keinen Druck im Präfix hat oder deren linker Preis null ist. Die Zeitpunkte von `right_ms - lead_ms` bis `known_ms` des rechten Extrems sind im Design negative Zeilen. `decide` liefert sie nicht, und ein Lauf auf seinen Zeilen zählt diese Verfehlen nicht. `decide` prüft auch `known_ms` des linken Extrems nicht. `Span` trägt weder die Seite noch `known_ms`.

`features` gibt `age_ms`, `n_prints`, `path_bps` zurück und nicht `remain_ms`. `score` zählt Treffer in Zeilen, nicht in Wenden. `split` lehnt überlappende Bereiche ab und gibt den Rest nicht zurück. Es prüft nicht, dass Read nach Discover liegt. Das Embargo ist dort nicht eingebaut. `read` baut es, `split` bleibt die Uhr.

Tests unter `polaris/tests` halten den Vertrag der vorhandenen Module, auch die Ablehnung in der Lead. Sie lesen das Band nicht.
