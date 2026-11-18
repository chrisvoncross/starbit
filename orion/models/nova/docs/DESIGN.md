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

Der Kopf der Suche ist die kurze Zeile mit Pinball in PyTorch. Ein Booster auf derselben Zeile ist ein erlaubter Kopf. JAX ist kein Block. Die Weite gehört nicht zu diesem Kopf. Sie sitzt auf den Merkmalen, die dieser PyTorch-Fit eingefroren hat. CatBoost rechnet sie, bis `MESSUNGEN.md` einen anderen vorfittbaren Quantilkopf nennt.

Der Coder ist bei kurzem X eine kurze Abbildung. Bei langem X ist er ein Zustand. Die Zelle kommt aus NX-AI/xlstm und wird nicht selbst geschrieben. In der Größe, die hier fittet, lag xLSTM auf Vorhersage-Benchmarks vor Mamba-2 ([On Subquadratic Architectures](https://arxiv.org/abs/2606.12364)). Mamba bleibt ein zulässiger Zustand. Beide bleiben nur, wenn der ganze Stand die späteren Stunden schlägt. Der Zustand gibt die zwei Abstände nicht aus.

## Eingabe

Am Schluss sind die geschlossenen Kerzen dieses Symbols bis zu diesem Schluss schon zu, in Zeitfolge (`zielbild.md`). Dazu die Trades bis zu diesem Schluss. Die nächste Kerze und ihre Trades sind die Antwort und gehen nicht hinein.

Das Fenster ist der Ring dieses Symbols (`orion/ingress`). Die Stunde ist die Datei. Der Ring überlebt sie. Liegt die nächste Kerze genau eine Kerze später, bleibt die Folge über diese Grenze ganz. Eine fehlende Kerze bleibt ein leerer Platz. Ein Loch, eine leere Stunde, ein Holdout oder ein Abstand, der kein Vielfaches der Kerze ist, reißt die Folge an dieser Stelle ab. Der Fit liest dieses Fenster. Das Stundentoken ist kein Merkmal.

Der Spec nennt, welche dieser Kerzen und welche Spalten der Fit sieht. Die Ausgabe bleibt die zwei Abstände.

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

Der Fit hat zwei Terme auf den Lernstunden. Der Kopf minimiert den Pinball bei der Hälfte, für jeden der zwei Abstände einzeln (`zielbild.md`). Die Hälfte ist der bedingte Median dieses Abstands ([Strictly Proper Scoring Rules](https://doi.org/10.1198/016214506000001437)). Der Coder zieht Fenster gleicher Form zusammen und verschiedene auseinander. Der Pinball darf den Vektor lesen. Er darf den Coder nicht allein formen. Die Nachbarschaften, die dabei entstehen, und ihr Fehler sind der Beitrag des Fits. Die These hat sie nicht benannt.

Die Vergleichsbasis bei leerem Speicher ist dieser Median, genommen auf den Lernstunden, angewandt auf die Stunden, die gerade werten.

Behalten auf den späteren Stunden heißt: der mittlere Pinball je Symbol, dann der ungewichtete Mittelwert über die Symbole, liegt streng unter dem der bisher behaltenen Folge. Ein Symbol, eine Stimme. Gleiches bleibt draußen. Eine Wertung, die ein Tor oder einen Experten für sich auf anderen Zeilen besteht, gilt nicht. Gezählt wird die eine Ausgabe je Schluss, in Ticks.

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

Ein Coder liest die letzten X geschlossenen Kerzen als Veränderungen, nicht als Preise. Er wird so gefittet, dass zwei Fenster derselben Form nahe beieinander liegen und verschiedene Formen fern. X steht im Spec. Ist X kurz, ist der Coder eine kurze Abbildung. Ist X lang, darf er ein Zustand sein. xLSTM ist dafür der erste Kandidat, Mamba der zweite. Der Kopf, der die zwei Abstände gibt, bleibt der Pinball der kurzen Zeile. Er liest den Vektor über ein Tor ([Regime-Aware Mixture of Experts](https://dl.acm.org/doi/10.1145/3844275.3844281)).

Coder, Tor und Kopf sind ein Stand. Eine zweite Gewichtsmenge für die Lage gibt es nicht. Nach dem Fit bleiben sie stehen. Am nächsten Schluss wird der Vektor aus den dann letzten X Kerzen neu gerechnet. Nahe am gelernten Ort geht dasselbe Tor auf, auch wenn keine Kerze dieselbe ist ([MERA](https://doi.org/10.1145/3701716.3715513)). Fern von jedem gelernten Ort gilt der Mittelpunkt der Lernstunden ([Regime-Aware Portfolio Management](https://arxiv.org/abs/2608.28252)).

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

Die Quote ist eine eigene Prüfung auf dem behaltenen Stand. Sie beginnt, wenn dieser Stand den Median der Lernstunden auf den späteren Stunden schlägt. Der Stand ist der PyTorch-Fit. Auf den Merkmalen, die er eingefroren hat, fittet CatBoost je Abstand ein oberes Quantil, nur auf den Lernstunden, bis `MESSUNGEN.md` einen anderen vorfittbaren Kopf nennt. Diesen Pinball schreibt der Bau nicht selbst. Danach setzt MAPIE mit vorgefitteten Modellen auf den Lenkstunden einen Aufschlag je Abstand und friert ihn ein ([Conformalized Quantile Regression](https://arxiv.org/abs/1905.03222)). Der Schnitt ist die Zeitfolge. Ein zufälliger Split, ein Jackknife und ein Nachziehen bei jeder Kerze finden nicht statt. Die Ausgabe bleibt das obere Quantil plus diesen Aufschlag. Ein Intervall um den Median wird daraus nicht. Die späteren Stunden lesen die Deckung einmal. Die Abhängigkeit der Kerzen lässt die austauschbare Garantie nicht in voller Schärfe gelten. Der Gewinn gegen eigenen Code ist der getrennte Schnitt und der endliche Quantil-Index. Eine schlechte Deckung löscht den Median nicht. Ein gemittelter Pinball über Median und Quantil gilt nicht. Die Quote ist keine Ausgabe der Suche. Ein Fehlschlag der Quote sagt nichts über die zwei Abstände, und ein Fehlschlag der Abstände nichts über die Quote.

## Naht

Zwei Stellen rufen ein Werkzeug. Der Rest des Laufs sieht die Bibliothek nicht.

Die Weite bekommt die Merkmale, die der PyTorch-Fit eingefroren hat, und die Abstände der Lernstunden. Sie gibt ein Modell zurück, das ohne diese Zeilen einen Quantilwert je Abstand nennt. MAPIE sieht nur dieses Modell. CatBoost ist der Körper, weil es das obere Quantil fittet und danach ohne die Lernzeilen antwortet. Es ist nicht der Schätzer der zwei Mediane und nicht der Sieger der Tabelle in `forecasting/`. Eine lineare Pinball-Schicht ist der andere Körper in `MESSUNGEN.md`. Der Aufruf bleibt derselbe.

Die Prototypen bekommen die Vektoren der Lernstunden und geben je Fenster eine Kennung zurück. sklearn Mini-Batch-k-Means ist der Körper. Eine andere Zuordnung ersetzt den Körper, nicht den Aufruf.

Ein Verzeichnis von Werkzeugen, das vor dem ersten Fit entsteht, ist keine Naht. Die Zelle des langen Blicks ist kein drittes Werkzeug. Sie ist der Zustand im Spec.

## Ordner

Der Bau liegt unter `orion/models/nova/`. Code liegt dort noch nicht. Die vorige Schleife liegt unter `altes/cosmo/`.

Gruppen gibt es, weil es verschiedene Gründe zur Änderung gibt. Eine Datei je Begriff wäre flach. Ein Paket je Werkzeug wäre die Naht, die vor dem Fit entsteht.

`read` kennt den Fit nicht. `fit` kennt die Weite nicht und öffnet keine Stunde. `width` und `proto` kennen die Schleife nicht. `exam` fittet nicht. `write` importiert PyTorch nicht. `run` ist der einzige Ort, der die Stunden an die Teile gibt. `search` behält nicht. `quote` fittet nicht und bewegt den Median nicht. `live` fittet nicht.

| Pfad | Tut |
|---|---|
| `hours.py` | Die drei Schnitte. Lernen, lenken, einmal später. Wer eine Stunde einer anderen Rolle gibt, steht hier und nicht in den Teilen. |
| `read/window.py` | Das Fenster aus dem Ring bis zum Schluss. Lücken bleiben Lücken. Das Stundentoken kommt nicht mit. |
| `read/label.py` | Die zwei Abstände in Ticks. Sieht die Merkmale nicht. |
| `fit/scale.py` | Ticks ab dem Schluss, `log1p`, Median und MAD der letzten S Kerzen. Die Skala geht als Zahl mit. Die Rückrechnung steht vor dem Pinball. |
| `fit/coder.py` | Kurze Abbildung oder Zustand. Die Zelle kommt aus NX-AI/xlstm. Sie gibt die Abstände nicht aus. |
| `fit/gate.py` | Liest den Vektor des Coders. |
| `fit/head.py` | Pinball der zwei Abstände. |
| `fit/loss.py` | Die zwei Terme. Der Pinball formt den Coder nicht allein. |
| `fit/project.py` | Eine Schicht auf die Kennung des Prototyps. Der Coder steht in diesem Schritt. Der Fehler wird nicht gelernt. |
| `fit/stand.py` | Eine Gewichtsmenge. Fittet auf den Lernstunden und friert ein. |
| `width/model.py` | Der Aufruf der Weite. Merkmale hinein, ein Modell heraus, das ohne die Lernzeilen einen Quantilwert je Abstand nennt. |
| `width/catboost.py` | Der Körper. Einzige Datei, die CatBoost importiert. |
| `width/linear.py` | Der andere Körper aus `MESSUNGEN.md`. Liegt erst, wenn die Zeile läuft. |
| `width/offset.py` | Der Aufschlag. Einzige Datei, die MAPIE importiert. Lenkstunden, dann eingefroren. Kein Nachziehen. |
| `proto/assign.py` | Vektoren hinein, eine Kennung hinaus. Einzige Datei, die sklearn importiert. |
| `exam/score.py` | Lädt nur eingefrorene Gewichte. Pinball je Symbol, dann ungewichtet. Behält oder verwirft. |
| `exam/report.py` | Schnitte, Tor je Zeile, Fehler je Nachbarschaft. Die Meldung an das nächste Schreiben. Behält nicht. |
| `write/spec.py` | Liest beide Speicher. Gibt einen Spec zurück. Liest die nächste Kerze nicht. |
| `store.py` | Die zwei Speicher. Bestandene und verworfene Specs, Gewichte, Fehler, Schnitte. |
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
