# Suche, Kombination, Griffraum

Stand 2026-12-26. Das ist die festgehaltene Recherche. Stufe 1 steht jetzt in Code, Tests, Config und Blueprint. Der erste Lauf dazu starb beim Nachahmen von `log(depth_flag)`. `teach` liest jetzt je Token-Schritt einen eigenen Prefix. Der nächste Lauf blieb fast ohne Lesart, weil Schweigen des Netzes die Suche schloss. `CANDIDATES` ist jetzt der Boden, auch bei Schweigen. Der Lauf danach starb mit einem CUDA-Speicherfehler. Die Copy-Stream-Tensoren merken jetzt den Compute-Stream. Der Checkpoint nimmt Netz und Optimizer zuerst auf die CPU. Der Lauf danach blieb nach zwei Lesarten stehen: der Boden war zugleich die Decke, Verbindungen zweier Samen kamen nicht in die Suche. Die Suche ändert und verbindet jetzt die offenen Samen. `DEPTH` bleibt die eine Satztiefe. `CANDIDATES` bleibt der Boden. Der lebende Baum steht in [Design](../design.md) und [Architektur](../architektur.md).

## Warum diese Datei

Das Netz kann auf dem Band etwas sehen und es trotzdem nicht nutzen. Nutzen heißt hier: eine Lesart rufen, die der Leser wirklich rechnet, und danach Entry und Stop besser setzen.

Die aktuelle Schleife findet selten solche Lesarten. Sie beißt sich auf den ersten Rohwert fest. Die autonome Erweiterung des Griffraums kommt erst danach. Zuerst muss die Suche offen bleiben, kombinieren und die Note über viele Lagen lesen.

## Gemessener Lauf 2026-12-25

Frischer Lauf ab 08:28 UTC, nach rund 45 Minuten gestoppt.

- 85 Wenden, 13 genannt, 1 Treffer.
- Alle 13 Nennungen waren Verkäufe. 4 Hochs richtig, 9 Tiefs falsch.
- Nenn-Loss 18,83 dann 9,43 dann 42,50.
- 46 von 85 Lesarten waren `ticker_rise_fall_rate_7d`.
- Behalten: fast nur Rohwerte. Zwei zusammengesetzte Sätze, beide nicht behalten.
- In den ersten 28 Wenden, vor dem ersten Behalten, kamen noch 9 verschiedene Lesarten, darunter 2 zusammengesetzte Sätze.
- Nach dem ersten Grammatik-Schritt wiederholte die Suche denselben Satz.

Die offenen Worktree-Änderungen zu Kontext, offener Richtung und Note des geschriebenen Paars sind in diesem Lauf gelaufen. Sauber bestätigt sind sie nicht. Die Seite kippte. Die Suche blieb zu.

## Was jetzt im Code steht

Eine Lesart ist ein Satz aus der Grammatik. Der Leser `read/interpret.py` rechnet ihn auf dem Band bis `t`. Fehlt die Zahl, bleibt die Lesart draußen.

`read_sentence` schreibt weiter den einen Satz des Netzes. `read_candidates` nimmt mindestens `CANDIDATES` lesbare Lesarten, auch wenn das Netz schweigt. `CANDIDATES` ist der Boden. Die Suche ändert und verbindet die offenen Samen. `DEPTH` bleibt die eine Satztiefe. Fehlt ein zweiter Same, kommt ein zweites lesbares Blatt dazu.

Training ruft diese Suche nach der Bestätigung. Auf dem lebenden Stempel sucht es nur, wenn das Netz fragt.

`consider` hält eine Lesart zuerst als Versuch. Nach `SEEK_TURNS` kommt sie in den Satz, wenn sie öfter hilft als schadet. Ist der Satz voll, ersetzt sie die schwächste. Eine behaltene Lesart fällt raus, wenn ihr Fehlen über `SEEK_TURNS` öfter hilft.

Die Grammatik lernt nur aufgenommene Sätze nach. `teach` in derselben Datei. Jeder Token-Schritt liest einen eigenen Prefix.

Neue Griffe können `admit` und `admit_body` in `read/grammar.py` anlegen. Der Lauf ruft das nicht.

Die Suche darf `factor`, `shift`, `recur` und `step` nicht schreiben. Diese Griffe brauchen eine Zahl. Die Zahlstelle ist zu. Der Leser kann die Griffe rechnen. Die Suche erreicht sie nicht.

`DEPTH` ist 4. `TRAIL` ist 64. Beide stehen in `config.py`.

## Die zwei Ebenen

**Idee.** Ein neuer Satz aus vorhandenen Griffen. Abstand zweier Ströme. Extrem seit einer Uhr. Verhältnis. Das Netz kann das selbst, wenn die Suche wirklich sucht.

**Griff.** Ein neues Verb. Eine neue Rechenvorschrift. Ohne Körper im Leser rechnet ein Name nichts.

Eine kleine Grundmenge reicht für viele Lesarten. Für jede Idee reicht sie nicht. Verschieben, gleitender Schnitt und Schwelle stehen im Katalog und sind für die Suche trotzdem tot, solange die Zahlstelle zu ist.

Sehen ohne nutzbare Aktion bleibt tot. Wenn das Band ein Muster zeigt und die Grammatik es nicht sagen kann, kann das Netz es nicht für Entry und Stop verwenden.

## Was 2026 an der Suche festhält

Ein automatischer Richter bleibt der Kern. FunSearch und AlphaEvolve lassen ein Modell vorschlagen und eine feste Funktion werten. Unsere Funktion ist `rest()`. Kleiner ist besser. Treffer bleibt die Prüfung, nicht der Loss.

TimeClaw, Mai 2026, beschreibt *tool-prior collapse*: nach frühem Erfolg beißt sich das System auf wenige Werkzeuge fest und sucht nicht weiter. Genau das zeigt der Lauf nach dem ersten behaltenen Rohwert.

TimeClaw hält die Suche so offen: mehrere Ausführungen prüfen, nach der Zahl vergleichen, das Bessere behalten. Ein Zug ohne zweiten Versuch reicht bei Zahlenaufgaben nicht.

TimeEvo, September 2026, lässt ein neues Werkzeug nur durch, wenn eine gepaarte Prüfung zeigt: es hilft mehr, als es kaputt macht. Eine einzelne bessere Lage reicht nicht. Ein Werkzeug, das später schadet, kommt wieder raus.

AlphaEvolve und FunSearch halten eine Population, keine Einzelidee. Gute Sätze werden geändert, kombiniert, ersetzt. Vielfalt bleibt, damit die Suche nicht in einer lokalen Lösung stehen bleibt. FunSearch teilt die Population in Inseln. AlphaEvolve mischt das mit MAP-Elites.

VolSDEFactor, Dezember 2026, und AlphaGen werten den ganzen Satz-Satz. Ein neuer Faktor kommt nur in den Pool, wenn der Pool besser wird. Ein Faktor, der allein hübsch aussieht und dem Pool schadet, bleibt draußen. Ist der Pool voll, ersetzt der bessere Satz den schwächeren.

AlphaCFG, Januar 2026, sucht Formeln unter einer Grammatik mit Baumsuche, nicht mit einem einzigen gierigen Tokenzug.

DreamCoder und LILO zeigen die zweite Ebene: wiederkehrende Satzstücke werden zu neuen Bausteinen. Das ist Griff-Wachstum aus gefundenen Ideen, nicht aus einem Namen ohne Rechnung.

Für Cosmo heißt das Root-Verhalten:

1. Mehrere Lesarten je Wende prüfen.
2. Eine Lesart nur behalten, wenn `rest` über viele Lagen fällt.
3. Behaltene Lesarten ändern, kombinieren, erweitern, ersetzen.
4. Den ganzen behaltenen Satz werten, nicht eine einzelne Lesart allein.
5. Eine behaltene Lesart streichen, wenn `rest` später steigt.
6. Die Grammatik lernt den Satz, der den behaltenen Satz verbessert.

Ohne diese sechs Punkte bleibt jede spätere Griff-Erweiterung auf derselben festgebissenen Suche sitzen.

## Die drei Stufen

### Stufe 1: Suchen

Das ist der nächste Bau. Noch ohne LLM.

Je Wende entstehen mehrere legale Sätze. Darunter neue Sätze und Änderungen behaltener Sätze: ein Blatt tauschen, einen Griff daraufsetzen, zwei behaltene Lesarten verbinden.

Jeder Satz wird gelesen. `rest()` des geschriebenen Paars wertet ihn. Behalten wird nur, was den behaltenen Satz über mehrere Wenden verbessert.

Eine behaltene Lesart, die später schadet, fällt raus.

Die Grammatik lernt den behaltenen Satz, nicht den ersten zufällig nützlichen Rohwert.

Die Suche bleibt unter der Maske. Schweigen bleibt erlaubt. Das kommende Extrem bleibt draußen.

### Stufe 2: Neue Verben

Erst wenn Stufe 1 steht.

Ein neuer Griff entsteht nur mit einem Körper, den der Leser ausführt. `admit_body` ist dafür schon da.

Zuerst die toten Katalog-Griffe öffnen, die der Leser schon rechnen kann: Zahl schreiben, dann `factor`, `shift`, `recur`, `step`. Das ist noch kein LLM. Das ist der vorhandene Raum.

Ein wirklich neuer Griff kommt nur, wenn die vorhandenen Griffe eine gemessene Lücke nicht sagen können. Die Note entscheidet. TimeEvo lässt genau solche Lücken-Werkzeuge nur nach gepaarter Prüfung zu.

### Stufe 3: Transformer und LLM

Erst wenn Stufe 1 steht und Stufe 2 an den vorhandenen Griffen hängt.

Der Transformer sieht das Band. Er sagt, was fehlt: eine Lücke, ein Fehlschlag, ein Zustand. Das kann ein kurzer Text oder ein Embedding sein.

Das LLM schlägt daraus einen neuen Satz oder einen neuen Griff mit Rechenvorschrift vor. Es liest das rohe Orderbuch nicht als Hauptseher.

Der Leser rechnet. `rest()` behält oder wirft weg. Ohne diese Prüfung erfindet ein LLM Namen ohne Rechnung.

Kombinieren bleibt Aufgabe des Transformers. Das LLM kommt erst, wenn ein neues Verb nötig ist.

Ein LLM auf dem rohen Limit-Orderbuch bleibt schwach. Chen und Glasserman, August 2026: ein LLM kann gültige Ereignisfolgen erzeugen und den Buchzustand trotzdem nicht halten.

## Reihenfolge

1. Suche und Kombination reparieren. Stufe 1.
2. Vorhandene tote Griffe öffnen, Zahlstelle auf. Teil von Stufe 2.
3. Neue Griffe aus gemessenen Lücken, mit Körper und Note.
4. LLM erst dann, als Vorschlaggeber für neue Verben, nie als Richter.

Die Seite, Hoch gegen Tief, ist ein eigener offener Fehler. Alle 13 Nennungen des letzten Laufs waren Verkäufe. Dieser Fehler gehört nicht in die Griff-Erweiterung. Er bleibt sichtbar und wird eigene Arbeit.

## Was diese Datei nicht startet

Kein Beweis. Kein Live. Kein `base.pt`. Kein neuer Trainingslauf aus dieser Datei allein.

Die Suche nach dem Cap-Umbau bleibt uncommitted, bis ein Lauf sie trägt. `CANDIDATES` ist 2 und der Boden. `SEEK_TURNS` ist 3. `POOL` ist 20.

## Quellen

- TimeClaw, Mai 2026: https://arxiv.org/abs/2605.10038
- TimeEvo, September 2026: https://arxiv.org/abs/2609.27277
- AlphaEvolve, 2025: https://arxiv.org/abs/2506.13131
- FunSearch, Nature 2023: https://www.nature.com/articles/s41586-023-06924-6
- VolSDEFactor, Dezember 2026: https://arxiv.org/abs/2612.03947
- AlphaGen, KDD 2023: https://arxiv.org/abs/2306.12964
- AlphaCFG, Januar 2026: https://arxiv.org/abs/2601.22119
- DreamCoder / LILO: https://arxiv.org/abs/2310.19791
- Do LLMs Understand Limit Order Book Dynamics?, August 2026: https://arxiv.org/abs/2608.23706
- I-PTC, November 2026: https://arxiv.org/abs/2611.01446
- RUC-TS, März 2026: https://doi.org/10.5281/zenodo.18899954
