# Bau

Die Uhr, das Label, der Pinball und die Naht im Ingress bleiben. Sie stehen in `hours.py`, `read/`, `exam/score.py`. Eine spätere Stunde erreicht den Fit nicht. Diese Grenze wird nicht neu gebaut.

## Nächste Rechnung

Die volle Zeile, eine geschlossene Kerze, mehr als eine Lernstunde. Die Prüfung ist der Pinball jedes Abstands bei 0,5. Das ist der bedingte Median. Die blinde Schätzung ist dieser Median der Lernstunden. Behalten gilt nur, wenn jedes Symbol streng darunter liegt. Ein Gleichstand behält nicht. Der Mittelwert der Tick-Pinballs behält nicht.

Eine weite, einseitige Höhe ist der zweite Wert. 0,8 ist der Startarm in `MESSUNGEN.md`. 0,9 steht dagegen. Die Zeile ist offen. 0,8 ist kein Ergebnis.

CatBoost fittet diese Höhen auf den Lernstunden. Die Lenkstunden wählen den Baum nicht. Die späteren Stunden werden einmal gelesen.

Ein zweiseitiges Intervall ist eine andere Prüfung. Sein Score ist der Intervall-Score, nicht der Pinball einer Höhe. Die Bibliothek dafür liegt nicht im Bau. 0,5 ist der Median und damit die Prüfung. 0,8 ist kein zweites Optimum.

Coder, Tor, Prototypen, Schreiber und die Weite auf drei Spalten sind gelöscht. Fenster 32 gegen 128 ist keine Suche.

## Gelaufen

Die Schritte darunter sind gelaufen. Sie sind nicht die nächste Rechnung. Die Dateien der Schritte 2 bis 4 sind gelöscht. Der Text hält den Befund. Er ist keine Bauanleitung. Module, die die nächste Rechnung nicht braucht, werden nicht angelegt.

## 1. Kopf

`read/window.py`, `read/label.py`, `fit/scale.py`, `fit/head.py`, `fit/stand.py`, `exam/score.py`, `hours.py`, `run.py`.

Der Kopf ist der kurze Pinball in PyTorch. Er friert auf den Lernstunden ein. Die Prüfung vergleicht seinen Pinball auf den späteren Stunden mit dem Median der Lernstunden. Ein Symbol, eine Stimme. Ohne Coder, ohne Tor, ohne Weite, ohne Aufschlag, ohne Prototypen.

Die Zahl kommt aus echten Stundendateien über den Ingress. `run` geht mit dem `Feed` durch die Uhr. Nach jeder Stunde kommt `release`, bevor die nächste Datei aufgeht. Die Lenkstunden werden freigegeben und nicht gefittet. Die späteren Stunden kommen danach, einmal, nur in die Prüfung. Dieser Lauf sah drei Spalten und ein Fenster. Das ist nicht die volle Zeile.

Eine künstliche Uhr beendet den Schritt nicht. Drei aufeinanderfolgende Stunden reichen für den Beweis: eine Lernstunde, eine Lenkstunde, eine spätere Stunde, mindestens zwei Symbole. Die mittlere Datei darf den Fit nicht erreichen, und die Naht zwischen zwei Dateien muss im Ring liegen. Zweihundert Stunden prüfen dieselbe Grenze noch einmal. Sie machen den Kopf nicht wahr.

Fertig, wenn diese zwei Zahlen von diesen Dateien stehen und ein Test zeigt, dass eine spätere Stunde den Fit nicht gesehen hat. Der Schritt wird erst dann committed.

## 2. Lage

`fit/coder.py` als kurze Abbildung, `fit/gate.py`, `fit/loss.py`. Der zweite Term zieht Fenster gleicher Form zusammen. Der Kopf liest den Vektor. Der Coder gibt die Abstände nicht aus.

Der Coder dieses Schritts ist die kurze Abbildung. Dieselbe Prüfung läuft daneben mit einem xLSTM-Coder auf einem langen Fenster. Beide Zahlen kommen von dieser GPU. Läuft die lange Zelle nicht, verlässt sie den Plan.

Fertig, wenn beide Zahlen auf den späteren Stunden neben der Zahl aus Schritt 1 stehen und ein Test zeigt, dass die spätere Stunde den Fit nicht gesehen hat.

## 3. Rückmeldung

`proto/assign.py`, `fit/project.py`, `exam/report.py`, `store.py`, `write/spec.py`.

Die Prototypen entstehen auf den Lernstunden. Der Projektor lernt die Kennung. Der Fehler je Nachbarschaft wird auf den Lenkstunden geschrieben und nicht gelernt. Das Schreiben liest den Speicher und gibt einen Spec zurück, ohne Sprachmodell. Ein Sprachmodell ersetzt diesen Schreiber, wenn die Meldung feststeht: die Kennung, der Fehler und, wenn der Schreiber einen Vektor annimmt, der Vektor. Ein Training dieses Modells gehört nicht zu diesem Bau. Das Schreiben liest die nächste Kerze nicht.

Der Schreiber dieses Laufs nannte bei leerem Speicher Fenster 32 und die drei Spalten, und danach Fenster 128, sobald eine Nachbarschaft über dem Median lag. Diese Regel ist keine Suche der Länge. Sie bleibt abgeschaltet, bis die volle Zeile unter der blinden Schätzung liegt.

Fertig war der Lauf, als eine zweite Runde nur aus den Speichern kam. Die Runde hat den Median nicht geschlagen.

## 4. Weite

`width/model.py`, `width/catboost.py`, `width/offset.py`.

Dieser Lauf fittete das Quantil 0,8 auf den drei Spalten aus Schritt 1 und zog den Aufschlag aus einer privaten MAPIE-Hilfsfunktion. Die öffentliche Klasse lief nicht. Die Deckung auf den späteren Stunden war eine eigene Zahl und lag nicht auf 0,8. Der Median blieb stehen. Der Lauf wird nicht wiederholt.

`width/linear.py` liegt erst, wenn die Zeile `Weite` in `MESSUNGEN.md` läuft.

Fertig, wenn die Deckung eine eigene Zahl neben dem Pinball des Medians ist.

## 5. Danach

`search/need.py`, `search/find.py`, `quote/check.py`, `live/step.py`.

Gebraucht streicht Stücke und fittet gedeckelte Teilmengen neu. Er behält nicht. Finden nimmt ein Stück aus dem Speicher und lässt die Suche K mal neu laufen. K setzt der Start. Die Quote liest die eingefrorene Weite auf dem behaltenen Stand und fragt, ob sie eine Maker-Quote gewesen wäre. Sie bewegt den Median nicht und fittet nicht. Das Live lässt den eingefrorenen Stand auf dem nächsten Schluss laufen. Eine geschlossene Kerze bewegt die Gewichte nicht.

Diese Dateien entstehen, wenn die volle Zeile den Pinball der blinden Schätzung auf den späteren Stunden schlägt. Vorher hat kein Stand eine Zahl, die eine Quote tragen kann. Der Zustand aus NX-AI/xlstm bleibt draußen, bis ein solcher Stand ein langes X nennt und damit besteht.

Die offenen Vergleiche bleiben in `MESSUNGEN.md`. Ein Schritt hier entscheidet sie nicht.
