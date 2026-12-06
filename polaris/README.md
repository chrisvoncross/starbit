# Polaris

Signaturen auf dem Helios-Band. Kein Modell, kein Training. Der Vertrag steht in [docs/DESIGN.md](docs/DESIGN.md) und [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Diese Datei sagt, was der Code davon tut und wie ein Auftrag läuft.

## Die Kette

| Paket | Tut |
| --- | --- |
| `ingress` | liest ein Fenster, entscheidet nicht |
| `order` | die Auftragsdatei und der eine Pass: suchen, einmal lesen, zwei Logs |
| `span` | `known_ms`, die Spanne zwischen zwei bestätigten Extrema, die Zeilen auf der Entscheidungsuhr, `positive` |
| `early` | `remain_ms >= lead_ms`, kein Schätzer |
| `prefix` | das Band in ganzen Ticks, die Uhr, das Raster und die Kanäle bis zur Entscheidung, das Stück des Bandes, an dem eine Zeile hängt |
| `family` | die Spalten der Familie `first`, fehlend statt erfunden |
| `group` | Trefferquote in Wenden, `min_hits`, die Bereiche |
| `select` | Tiefe eins: eingefrorene Schwellen, zwei Regeln je Schwelle, ein Sieger |
| `read` | Embargo, eine Zählung |
| `log` | `discover.txt` und `read.txt` |

`starlabs/fold_map.py` hat die Map unter `docs/maps/` erzeugt und hängt sonst nicht an dieser Kette. Kein Paket der Kette importiert `starlabs`, `ingress` oder etwas außerhalb von `polaris`.

## Die Zeile

Eine Zeile ist ein Punkt der Entscheidungsuhr, ein Vielfaches von `decide_ms` auf der Epoche, je Ziel-Faltung. Sie liegt in `[known_ms links, known_ms rechts)`. `known_ms` ist `(t1 // fold_ms + 1) * fold_ms`, `t1` der erste Druck nach `run_end_ms`. Kein Zeitpunkt wird relativ zu einem Extrem gesetzt.

Positiv ist die Zeile, wenn `rechtes Extrem − Entscheidung` in `[lead_ms, horizon_ms]` liegt. Die Lead ist kein Zeilenfilter. Eine Entscheidung, deren Restzeit unter der Lead liegt, auch null oder negativ, weil das Extrem schon gedruckt und noch nicht bestätigt ist, bleibt als negative Zeile im Nenner. Wer sie streicht, streicht Verfehlen.

Spalten lesen nur Drucke mit `recv_ms` kleiner oder gleich der Entscheidung und aus der Map nur das linke Extrem: Zeit, Preis, Seite. Die Restzeit ist das Ziel und keine Spalte. Die Spalten bekommen `span.Seen`, und darin steht nichts vom rechten Extrem.

## Die Familie

`first`, drei Gruppen, Versatz null. Bei `z` Ziel-Faltungen und `k` Kanal-Faltungen `5z + 3·k(k+1)/2 + (k+1)` Spalten, je Spalte und Quantil zwei Regeln.

- `within:<fold>:{age_ms,n_prints,net_bps,against_share,adverse_bps}`. `net_bps` liegt in Laufrichtung: nach einem Hoch der Rückgang seit dem Hoch, nach einem Tief der Anstieg seit dem Tief. Das Vorzeichen der Seite ist keine Spalte.
- `pair:<a>:<b>:{pearson,spearman,against}` über den feinen Strom und die Kanal-Faltungen auf dem Raster des Präfixes.
- `level:<channel>:robust_z`: der letzte Wert gegen Median und MAD der Rasterpunkte davor. Der letzte Wert zählt nicht mit.

Fehlend bleibt fehlend: weniger als `min_points` Punkte, ein konstanter Kanal, MAD null, kein Schritt mit Vorzeichen. Eine Regel, die einen fehlenden Wert verlangt, feuert nicht. Das Raster ist fest in Millisekunden. Eine längere Spanne hat mehr Schritte, keine Spanne wird auf eine Schrittzahl gezogen.

Alle 90 Faltungen der Map sind ein zulässiger Auftrag: 12 826 Spalten. Eine kürzere Liste ist ein kleinerer Auftrag. Der Code nimmt jede Liste.

`family.row` rechnet eine Zeile aus einem Präfix, Pearson und Spearman mit `scipy.stats.pearsonr` und `spearmanr`, gelesen wird `.statistic`. Das ist die Referenz. Der Lauf ruft scipy nicht je Paar und Zeile auf, das wird bei 4095 Paaren nicht fertig. `family.frame` rechnet dieselben Zahlen für alle Paare eines Präfixes aus exakten Summen ganzer Ticks und ganzer Ränge. Die Tests halten jede Spalte gegen die Referenz.

## Die Auswahl

Die Güte ist die Trefferquote in Wenden: verschiedene rechte Extrema, auf denen die Regel feuert und die Zeile positiv ist, durch die verschiedenen rechten Extrema, auf denen sie feuert. `min_hits` zählt dieselben Extrema. Zeilenzahlen stehen im Log und ordnen den Sieger nicht.

Tiefe eins ist eine Schleife über Spalten und Schwellen. Die Schwellen sind `np.quantile` der finiten Werte des Suchbereichs und werden als Zahlen eingefroren. Sieger ist die höchste Trefferquote, dann die meisten getroffenen Wenden, dann der frühere Regelname. Erreicht keine Regel `min_hits`, gibt es keinen Sieger und kein Lesen.

pysubgroup ist nicht das Werkzeug der ersten Fassung und wird nicht importiert. Es gehört zum späteren Auftrag Tiefe zwei, mit `LiftQF` und festen `Condition`. WRAcc ist nicht die Güte. Kein p-Wert wird gelesen, keine Permutation gerechnet. STUMPY, aeon, hyppo, dcor und statsmodels laufen in dieser Fassung nicht.

## Der Auftrag

Eine TOML-Datei unter `docs/orders/`. Sie nennt, bevor eine Zahl existiert: `family`, `map`, `target_folds`, `channel_folds`, `grid_ms`, `decide_ms`, `lead_ms`, `horizon_ms`, `min_hits`, `min_points`, `quantiles`, `discover`, `read`, `embargo_ms`, `columns`, `candidates`. Fehlt ein Feld, steht eines zu viel darin, oder stimmt eine der beiden Zahlen nicht mit den Listen, läuft der Auftrag nicht.

```
PYTHONPATH=/workspace/starbit python3 -m polaris.order polaris/docs/orders/<auftrag>.toml --check
PYTHONPATH=/workspace/starbit python3 -m polaris.order polaris/docs/orders/<auftrag>.toml --scratch <verzeichnis> [--scratch-bytes N]
```

`--check` sagt, was der Auftrag kostet: Zeilen, Wenden, Rasterschritte, Bytes, mit `--sample N` die Rechenzeit auf `N` Suchzeilen. Es liest kein Etikett.

Der Pass schreibt `docs/runs/span/<utc>/discover.txt` und danach `docs/runs/span/<utc>/read.txt`. Das Suchlog sieht nur den Suchbereich. Erst wenn es geschrieben ist, werden die Lesezeilen gebaut. Eine Lese-Zeile bleibt nur, wenn ihr Stück des Bandes später beginnt als das späteste `known_ms` eines rechten Extrems im Suchbereich plus `embargo_ms`. Das Leselog ist eine Zeile: die eingefrorene Regel, einmal gezählt.

Der Suchrahmen liegt weder im Speicher noch ganz auf der Platte. Seine Spalten laufen in Gruppen: die Spalten innerhalb der Faltung und die Werte gegen die eigene Reihe, dann jede Paar-Statistik, weiter geteilt, bis eine Gruppe in das Scratch-Verzeichnis passt. Eine Gruppe wird in Zeilenteilen gerechnet, spaltenweise geschrieben, blockweise durchsucht und gelöscht, bevor die nächste gerechnet wird. Eine Spalte hat in jeder Gruppe dieselbe Zahl, die Gruppen ändern die Suche nicht. `--scratch-bytes` nennt, wie viel dort höchstens zugleich liegen darf. Ohne die Angabe ist es die Hälfte dessen, was das Verzeichnis als frei meldet. Ein Kontingent sieht diese Meldung nicht. Ein abgebrochener Pass rechnet auf demselben Scratch-Verzeichnis nur, was fehlt.

Ein Lesebereich wird einmal gelesen. Ein Auftrag, dessen Lesebereich einen berührt, den ein `read.txt` unter `docs/runs/span/` schon nennt, läuft nicht. Ein nächster Auftrag übernimmt aus dem Leselog nichts.

## Tests

```
PYTHONPATH=/workspace/starbit python3 -m pytest polaris/tests -q
```

Die Tests bauen ein kleines Band und seine Map selbst und lesen das Band auf der Platte nicht. Sie brauchen `numpy`, `scipy`, `pyarrow` und `pytest`. Die Tests des Ingress liegen unter `ingress/tests` und brauchen dessen eigene Abhängigkeiten.

## Stand

Die Abschnitte „Stand“ in `docs/ARCHITECTURE.md` beschreiben die Pakete vor dieser Fassung. Jetzt gilt die Tabelle oben: alle Pakete der Kette sind da, `span` trägt Seite und `known_ms`, `group` zählt Wenden, und die Zeitpunkte von `right_ms − lead_ms` bis `known_ms` des rechten Extrems sind negative Zeilen.

Der erste Auftrag ist `docs/orders/first-90x90.toml`. Er ist einmal gelaufen, seine Logs liegen unter `docs/runs/span/20261205T172102Z/`. Sein Lesebereich reicht bis zum Ende des Fensters der Map `20261205T121154Z` und ist verbraucht. Ein nächster Auftrag braucht einen Bereich, den noch kein Leselog nennt.
