# Design

Die Fähigkeiten stehen in `ARCHITECTURE.md`. Hier stehen die Festlegungen für den Bau.

## Spec

Gespeichert wird ein Spec und, nach einem sauberen Fit, die eingefrorenen Gewichte. Der Satz daneben ist nur sein Name ([DiscoPER](https://arxiv.org/abs/2607.01131)).

Der Spec nennt:

- die Spalten der geschlossenen Kerzen und der Trades bis zu diesem Schluss
- das Fenster, wie viele dieser Kerzen der Block liest
- den Block
- den Verlust
- die Suchtiefe
- das Tor, oder dass keins mitredet

Er nennt keine Schwelle und kein Gewicht. Das Sprachmodell schreibt den Spec. Es schreibt die Prognose nicht. Es muss die Lage nicht vorher benennen. Es schaltet den Coder an oder aus.

## Block

Die erste Rechnung ist kein Suchkopf. Sie ist CatBoost auf der vollen Zeile, eine Kerze, Quantile 0,5 und 0,8. JAX ist kein Block. Eine kurze PyTorch-Zeile auf drei Spalten ist gelaufen und hat den Median nicht geschlagen. Ein Coder sitzt nicht auf dieser Rechnung. Ein Booster auf einer dünnen Zeile ist kein Ersatz für die volle Zeile.

Der Coder ist bei kurzem X eine kurze Abbildung. Bei langem X ist er ein Zustand. Die Zelle kommt aus NX-AI/xlstm und wird nicht selbst geschrieben. In der Größe, die hier fittet, lag xLSTM auf Vorhersage-Benchmarks vor Mamba-2 ([On Subquadratic Architectures](https://arxiv.org/abs/2606.12364)). Mamba bleibt ein zulässiger Zustand. Beide bleiben nur, wenn der ganze Stand die späteren Stunden schlägt. Der Zustand gibt die zwei Abstände nicht aus.

## Eingabe

Am Schluss sind die geschlossenen Kerzen dieses Symbols bis zu diesem Schluss schon zu, in Zeitfolge (`zielbild.md`). Dazu die Trades bis zu diesem Schluss. Die nächste Kerze und ihre Trades sind die Antwort und gehen nicht hinein.

Das Fenster ist der Ring dieses Symbols (`orion/ingress/nebula`). Die Stunde ist die Datei. Der Ring überlebt sie. Liegt die nächste Kerze genau eine Kerze später, bleibt die Folge über diese Grenze ganz. Eine fehlende Kerze bleibt ein leerer Platz. Ein Loch, eine leere Stunde, ein Holdout oder ein Abstand, der kein Vielfaches der Kerze ist, reißt die Folge an dieser Stelle ab. Der Fit liest dieses Fenster. Das Stundentoken ist kein Merkmal.

Die erste Rechnung sieht jede Spalte der einen geschlossenen Kerze. Ein Fenster über mehrere Kerzen und eine Auswahl von Spalten kommen erst, wenn diese Zeile auf den späteren Stunden unter der blinden Schätzung liegt. Die Ausgabe bleibt die zwei Abstände.

## Skala

Ingress skaliert nicht. Die Einheit der Antwort und die Eingabe des Netzes sind zwei verschiedene Dinge.

Die Antwort bleibt in Ticks. Die zwei Abstände sind `(Hoch − Schluss) / Tick` und `(Schluss − Tief) / Tick` der nächsten Kerze. Der Tick ist der des Symbols aus den Stunden, die der Fit sehen darf. Der Pinball rechnet diese Ticks, nach jeder Rückrechnung. Eine Zahl im normalisierten Raum behält nichts.

Preisniveaus werden Ticks ab dem Schluss der Zeile. Stückzahlen und Umsätze gehen als `log1p`. Verhältnisse, Raten und Zeiten bleiben. Danach teilt der Fit die Tick-Kanäle durch eine robuste Skala. Diese Skala ist nicht die Stunde und nicht von selbst das Fenster des Coders. Sie ist Median und MAD der Tick-Änderungen auf den letzten S geschlossenen Kerzen. S nennt der Spec. Jüngere und ältere Kerzen in diesen S wiegen gleich. Eine Lücke zählt als fehlende Kerze und erfindet keine. Diese Skala geht als eigene Zahl in den Kopf. Die Ausgabe wird mit ihr zurück in Ticks gerechnet, bevor der Pinball zählt ([Noise or Signal?](https://arxiv.org/abs/2510.04667)).

S wählt die Lenkstunde aus einer kleinen Liste, die vor der ersten Lenkstunde feststeht. Die späteren Stunden lesen diese Wahl einmal. Eine Stunde als Datei ist keine dieser Längen. Eine Skala über alle Zeilen des Laufs ist verboten. Sie sieht die Prüfung.

Eine gelernte affine Skala je Kanal bleibt draußen. Der Maßstab liegt schon als Zahl im Kopf, die Rückrechnung stellt die Ticks her. Die affine Schicht ändert die Schiefe nicht und hat in der Messung keinen Gewinn gebracht ([On the Role of Reversible Instance Normalization](https://arxiv.org/abs/2603.11869)). Sie ist damit nicht widerlegt. Sie ist für diesen Bau überflüssig.

Ob der Pinball in Ticks, Basispunkten oder Spannen schärfer ist, entscheidet dieselbe spätere Stunde nicht nebenbei. Die drei offenen Vergleiche stehen in `MESSUNGEN.md`. Sie enden, bevor Specs in der gewählten Einheit gegeneinander antreten. Ein Wechsel danach löscht die behaltenen Specs. Der Start bleibt bei Ticks, solange die Messung offen ist.

Nach der Umrechnung gilt Hoch ≥ Tief. Der Kopf gibt die zwei Abstände so ab, dass diese Ordnung steht.

## Stunden

Der Start setzt drei Schnitte, in Zeitfolge, ohne Überlappung.

- Lernstunden bewegen die Gewichte.
- Lenkstunden wählen den nächsten Spec. Ihre Zahl steht im Speicher und geht in die nächste Runde.
- Spätere Stunden lesen einen Spec einmal. Danach ist diese Zahl verbraucht. Eine neue Suche braucht neue spätere Stunden. Dieselben noch einmal zu lesen verbraucht die Prüfung.

Ein gemischter Rest derselben Stunden mischt die Zukunft in die Prüfung und gilt nicht ([DiscoPER](https://arxiv.org/abs/2607.01131)).

## Daten

Knapp sieben Wochen, etwa 600 Symbole. Die Kerzen verschiedener Symbole sind verschiedene Stichproben. Spread, Weg und Buch sind nicht dieselben. Der Coder und der Kopf dürfen sie in den Lernstunden als verschiedene Fenster sehen.

Dieselbe Uhrzeit ist keine zweite Zukunft. Ein Stoß zu dieser Uhr liegt in vielen Büchern zugleich. Sechshundert Symbole bestätigen diesen Stoß nicht sechshundertmal ([Estimating Standard Errors in Finance Panel Data Sets](https://doi.org/10.1093/rfs/hhn053)). Die drei Schnitte sind Schnitte der Uhr, für alle Symbole dieselben. Die Zukunft eines Symbols bleibt draußen, auch wenn ein anderes Symbol sie schon in der Kerze zeigt.

Der Start setzt wenige Runden auf den Lenkstunden und K klein, bevor die erste Zahl gesehen wird. Die Zahl richtet sich nach den Wochen, nicht nach den Zeilen. Ein zweiter Blick auf dieselben späteren Stunden erzeugt keine neue Woche.

## Verlust

Die erste Rechnung hat einen Term. CatBoost minimiert den Pinball bei 0,5 und, als offenen Start, bei 0,8, je Abstand, nur auf den Lernstunden. 0,5 ist der bedingte Median dieses Abstands ([Strictly Proper Scoring Rules](https://doi.org/10.1198/016214506000001437)). Der zweite Term, Fenster gleicher Form, sitzt nicht auf dieser Rechnung. Er kommt erst, wenn jedes Symbol beim Median unter seiner eigenen Basis liegt.

Die Vergleichsbasis bei leerem Speicher ist dieser Median, genommen auf den Lernstunden, angewandt auf die Stunden, die gerade werten.

Behalten auf den späteren Stunden heißt: jedes Symbol liegt mit seinem Pinball streng unter seiner eigenen Basis aus den Lernstunden. Ein Symbol, eine Stimme. Der Mittelwert der Tick-Pinballs ist keine Stimme, solange die Abstände der Symbole in verschiedenen Größen liegen. Gleiches bleibt draußen. Eine Wertung, die ein Tor oder einen Experten für sich auf anderen Zeilen besteht, gilt nicht. Gezählt wird die eine Ausgabe je Schluss, in Ticks.

## Prüfung

Prüfen fittet nicht. Es lädt die eingefrorenen Gewichte und schreibt die Zahl der Stunden, die es liest.

Scheitert der Fit oder die Ausführung, bleibt der Spec. Der Fit wird korrigiert und wiederholt. Erst ein sauberer Lauf behält oder verwirft ([AutoDiscovery](https://arxiv.org/abs/2507.00310)).

Zwei Specs, die auf jeder Lernzeile innerhalb eines Ticks dieselben Abstände liefern, sind einer ([AutoDiscovery](https://arxiv.org/abs/2507.00310)).

Ein Zwischenspec muss die späteren Stunden nicht allein bestehen. Er bleibt, wenn ein späterer Spec seine Gewichte oder seine Spalten benutzt und dieser besteht ([Self-Ask](https://arxiv.org/abs/2210.03350)).

## Schnitt

Die Schnitte stehen fest, bevor die späteren Stunden gelesen werden. Stunde des Tages, Eimer der bisherigen Spanne, Symbol, Eimer des Spreads. Das sind Störfaktoren. Sie sind nicht die Lage.

Für einen Spec ohne Tor: liegt der Vorsprung nur in einem dieser Schnitte, ist dieser Schnitt die Rechnung. Der Spec wird verworfen. Die Tabelle nennt den Schnitt.

Ein Satz an die nächste Runde, der einen Störfaktor behauptet, rechnet nichts. Die Tabelle rechnet.

## Lage

Lage, Rückmeldung, Gebraucht und Finden starten, wenn die volle Zeile auf den späteren Stunden unter der blinden Schätzung liegt. Vorher erzeugt ein Spec dieser Art dieselbe dünne Rechnung noch einmal.

Ein Coder liest die letzten X geschlossenen Kerzen als Veränderungen, nicht als Preise. Er wird so gefittet, dass zwei Fenster derselben Form nahe beieinander liegen und verschiedene Formen fern. X steht im Spec. Ist X kurz, ist der Coder eine kurze Abbildung. Ist X lang, darf er ein Zustand sein. xLSTM ist dafür der erste Kandidat, Mamba der zweite. Der Kopf, der die zwei Abstände gibt, bleibt der Pinball der kurzen Zeile. Er liest den Vektor über ein Tor ([Regime-Aware Mixture of Experts](https://dl.acm.org/doi/10.1145/3844275.3844281)).

Coder, Tor und Kopf sind ein Stand. Am Schluss laufen sie in einem Durchlauf. Der Kopf sieht den Vektor. Getrennt wird nur gebaut und gewertet, damit ein Teil, dessen Wegfall den Pinball nicht verschlechtert, draußen bleibt. Eine zweite Gewichtsmenge für die Lage gibt es nicht. Nach dem Fit bleiben sie stehen. Am nächsten Schluss wird der Vektor aus den dann letzten X Kerzen neu gerechnet. Nahe am gelernten Ort geht dasselbe Tor auf, auch wenn keine Kerze dieselbe ist ([MERA](https://doi.org/10.1145/3701716.3715513)). Fern von jedem gelernten Ort gilt der Mittelpunkt der Lernstunden ([Regime-Aware Portfolio Management](https://arxiv.org/abs/2608.28252)).

## Rückmeldung

Nach dem Fit von Kopf und Coder steht der Coder. Auf den Lernstunden legt sklearn die Vektoren als Mini-Batch-k-Means zu Prototypen. Eine eigene Schleife nicht. Der Projektor ist eine Schicht von dieser Dimension in den Eingaberaum des Schreibers. Er fittet auf den Lernstunden. Der Coder bleibt in diesem Schritt stehen. Das Ziel ist die Kennung des Prototyps, dem das Fenster gehört. Der Fehler wird dabei nicht gelernt. Er wird danach auf den Lenkstunden gerechnet und liegt als Zahl neben dem Vektor. Sonst läse das Schreiben die Lernstunden aus dem Vektor. Die Meldung ist der projizierte Vektor, die Kennung und der Fehler. Sie ist keine Uhrzeit. Das Schreiben leitet den nächsten Spec daraus ab. Ein Satz ist nicht die Meldung. Der Vektor ist nicht die Prognose ([TS-Reasoner](https://arxiv.org/abs/2510.03519)).

Nimmt der Schreiber keinen Vektor in seinem Eingaberaum an, fällt der Projektor weg. Die Meldung ist dann die Kennung und der Fehler. Dieselbe Tabelle.

Das Sprachmodell muss die Form nicht vorher benennen. Es muss den Coder im Spec anschalten. Ohne Coder gibt es keine Nachbarschaft, keinen Prototyp und keine Rückmeldung dieser Art.

## Gebraucht

Die Stücke eines Specs sind Spaltengruppe, Fenster, Coder, Tor, Kopf und Verlust. Gebraucht heißt: jede Teilmenge, die besteht, enthält das Stück ([Feature Necessity and Relevancy](https://arxiv.org/abs/2210.15675)). Alle Teilmengen zu fitten wächst zu schnell.

Der Bau streicht zuerst ein Stück. Bleibt der Vorsprung weg, ist das Stück ein Kandidat. Stücke, die allein entbehrlich wirken und zu zweit nicht, werden als Paar neu gefittet. Das sieht Abhängigkeiten, die das einzelne Streichen verpasst ([Disentangling Interactions](https://arxiv.org/abs/2410.23772)). Die Zahl der Refits ist gedeckelt. Was darüber liegt, bleibt unbestimmt.

## Finden

Das Stück aus dem Speicher nehmen und die Suche ab dort neu laufen lassen. Das wird K mal wiederholt. Ein Log des ersten Laufs reicht nicht.

Kommt ein Spec, der auf den späteren Stunden besteht, war das Stück zum Finden nicht nötig. Kommt keiner, gilt das für diese K Läufe. Ein Abschluss über alle denkbaren Ersatzwege steht nicht fest. K setzt der Start.

## Schleife

Schreiben liest beide Speicher ganz: Specs, ob die Gewichte stehen, Fehler auf den Lenkstunden, Schnitttabellen, Tore, und die Nachbarschaften mit Prototypkennung, projiziertem Vektor und Fehler. Es liest die nächste Kerze nicht. Es gibt einen Spec zurück. Sind die Speicher leer, ist der Spec frei. Auch später darf ein freier Spec neben dem abgeleiteten stehen.

Fitten liest den Spec und die Lernstunden. Es schreibt die eingefrorenen Gewichte oder den Fehler der Ausführung. Es liest die Lenkstunden und die späteren Stunden nicht.

Wählen liest die Gewichte und die Lenkstunden. Die Zahl geht in den Speicher der Runde. Sie behält nicht für die späteren Stunden.

Prüfen liest die Gewichte einmal auf den späteren Stunden und schreibt Behalten oder Verwerfen, den Pinball und die Schnitte.

Ableiten ist das nächste Schreiben. Es ist kein eigener Entscheider.

Teilmengen und der neue Lauf ohne ein Stück bleiben Prüfungen an einem bestandenen Spec.

## Live

Der behaltene Stand läuft auf dem nächsten Schluss, ohne die Gewichte zu bewegen. Eine Kerze, die danach schließt, darf in die Lernstunden einer neuen Runde. Diese Runde hat eigene Lenkstunden und eigene spätere Stunden. Erst ihre bestandene Prüfung ersetzt den Stand.

## Maker

Die Quote ist eine eigene Prüfung auf dem behaltenen Stand. Sie beginnt, wenn jedes Symbol mit dem Pinball bei 0,5 unter seiner eigenen Basis liegt. Diesen Pinball schreibt der Bau nicht selbst. CatBoost fittet den Median und, als offene zweite Höhe, den Start 0,8. Der Schnitt ist die Zeitfolge. Ein zufälliger Split, ein Jackknife und ein Nachziehen bei jeder Kerze finden nicht statt. Ein zweiseitiges Intervall hat einen anderen Score, den Intervall-Score. Es ist diese Prüfung nicht. Die späteren Stunden werden einmal gelesen. Eine schlechte Deckung löscht den Median nicht. Die Quote ist keine Ausgabe der Suche.

## Naht

Zwei Stellen rufen ein Werkzeug. Der Rest des Laufs sieht die Bibliothek nicht.

Die erste Rechnung bekommt die volle Zeile und die Abstände der Lernstunden. Sie gibt ein Modell zurück, das ohne diese Zeilen den Median je Abstand nennt. CatBoost ist der Körper. Eine lineare Pinball-Schicht ist der andere Körper in `MESSUNGEN.md` und liegt erst, wenn diese Zeile eine Zahl hat.

Ein Verzeichnis von Werkzeugen, das vor dem ersten Fit entsteht, ist keine Naht. Die Zelle des langen Blicks liegt nicht im Baum. Sie kommt erst, wenn der Median je Symbol behält.

## Ordner

Der Bau liegt unter `orion/models/nova/`. Die Uhr, das Label, der Pinball und die volle Zeile liegen. Der Finder auf der dünnen Zeile ist gelöscht. Die vorige Schleife liegt unter `altes/cosmo/`.

Gruppen gibt es, weil es verschiedene Gründe zur Änderung gibt. Eine Datei je Begriff wäre flach. Ein Paket je Werkzeug wäre die Naht, die vor dem Fit entsteht.

`read` kennt den Fit nicht. `fit` öffnet keine Stunde. `exam` fittet nicht. `run` ist der einzige Ort, der die Stunden an die Teile gibt. `search` behält nicht. `quote` fittet nicht und bewegt den Median nicht. `live` fittet nicht.

| Pfad | Tut |
|---|---|
| `hours.py` | Die drei Schnitte. Lernen, lenken, einmal später. Wer eine Stunde einer anderen Rolle gibt, steht hier und nicht in den Teilen. |
| `read/window.py` | Das Fenster aus dem Ring bis zum Schluss. Lücken bleiben Lücken. Das Stundentoken kommt nicht mit. |
| `read/label.py` | Die zwei Abstände in Ticks. Sieht die Merkmale nicht. |
| `fit/scale.py` | Ticks ab dem Schluss, `log1p`, Median und MAD der letzten S Kerzen. Die Skala geht als Zahl mit. Die Rückrechnung steht vor dem Pinball. |
| `fit/head.py` | Pinball der zwei Abstände. |
| `fit/stand.py` | Eine Gewichtsmenge. Fittet auf den Lernstunden und friert ein. |
| `row/model.py` | Die volle Zeile. Einzige Datei, die CatBoost importiert. Median, und der offene Start 0,8. |
| `exam/score.py` | Pinball je Symbol. Behält nur, wenn jedes Symbol unter seiner eigenen Basis liegt. |
| `record/log.py` | Je Teil, was er gelesen und zurückgegeben hat. |
| `run.py` | Schreiben, fitten, wählen, prüfen, in dieser Folge. |
| `search/need.py` | Gebraucht. Streicht Stücke und fittet gedeckelte Teilmengen neu. Ruft den Fit. Behält nicht. Die Datei liegt mit Schritt 5. |
| `search/find.py` | Finden. Nimmt ein Stück aus dem Speicher und lässt die Suche K mal neu laufen. K setzt der Start. Die Datei liegt mit Schritt 5. |
| `quote/check.py` | Die Quote. Eigene Prüfung auf dem behaltenen Stand. Liest die eingefrorene Weite und fragt, ob sie eine Maker-Quote gewesen wäre. Bewegt den Median nicht. Fittet nicht. Die Datei liegt mit Schritt 5. |
| `live/step.py` | Das Live. Der eingefrorene Stand auf dem nächsten Schluss. Eine geschlossene Kerze bewegt die Gewichte nicht. Fittet nicht. Die Datei liegt mit Schritt 5. |
| `tests/` | Dieselben Grenzen, auf Fenstern im Speicher. |

Die vier Pfade sind benannt. Die Dateien entstehen in Schritt 5 von `BAU.md`, wenn der erste Stand eine Zahl hat. Ein leeres Modul davor ist keine Planung.

Die zwei Speicher und die Gewichte sind Dateien des Laufs. Welches Sprachmodell `write` aufruft, steht hier nicht fest.

## Protokoll

Jeder Teil schreibt, was er gelesen hat und was er zurückgegeben hat. Fitten schreibt den Fehler der Ausführung und den Fehler je Nachbarschaft. Prüfen schreibt den Pinball, die Schnitte und das Tor je Zeile. Hängt ein Lauf, ist der letzte geschriebene Teil der Ort.

## Quellen

- [DiscoPER](https://arxiv.org/abs/2607.01131), 2026.
- [AutoDiscovery](https://arxiv.org/abs/2507.00310), 2025.
- [Self-Ask](https://arxiv.org/abs/2210.03350), Press et al., 2023.
- [Regime-Aware Mixture of Experts](https://dl.acm.org/doi/10.1145/3844275.3844281), 2026.
- [MERA](https://doi.org/10.1145/3701716.3715513), 2025.
- [Regime-Aware Portfolio Management via Retrieval-Augmented LLM-Guided Expert Switching](https://arxiv.org/abs/2608.28252), 2026.
- [TS-Reasoner](https://arxiv.org/abs/2510.03519), 2025.
- [Estimating Standard Errors in Finance Panel Data Sets](https://doi.org/10.1093/rfs/hhn053), Petersen, 2009.
- [On Subquadratic Architectures](https://arxiv.org/abs/2606.12364), 2026.
- [Strictly Proper Scoring Rules, Prediction, and Estimation](https://doi.org/10.1198/016214506000001437), Gneiting und Raftery, 2007.
- [Noise or Signal?](https://arxiv.org/abs/2510.04667), Huang et al., 2025.
- [On the Role of Reversible Instance Normalization](https://arxiv.org/abs/2603.11869), 2026.
- [Conformalized Quantile Regression](https://arxiv.org/abs/1905.03222), Romano, Patterson und Candès, 2019.
- [Feature Necessity and Relevancy](https://arxiv.org/abs/2210.15675), 2022.
- [Disentangling Interactions and Dependencies in Feature Attribution](https://arxiv.org/abs/2410.23772), 2024.
