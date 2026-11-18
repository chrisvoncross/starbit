# Bau

Die Reihenfolge aus `DESIGN.md` unter `Ordner`. Ein Schritt endet mit einer Zahl. Der nächste beginnt danach. Module, die der Schritt nicht braucht, werden nicht angelegt.

## 1. Kopf

`read/window.py`, `read/label.py`, `fit/scale.py`, `fit/head.py`, `fit/stand.py`, `exam/score.py`, `hours.py`, `run.py`.

Der Kopf ist der kurze Pinball in PyTorch. Er friert auf den Lernstunden ein. Die Prüfung vergleicht seinen Pinball auf den späteren Stunden mit dem Median der Lernstunden. Ein Symbol, eine Stimme. Ohne Coder, ohne Tor, ohne Weite, ohne Aufschlag, ohne Prototypen.

Die Zahl kommt aus echten Stundendateien über den Ingress. `run` geht mit dem `Feed` durch die Uhr. Nach jeder Stunde kommt `release`, bevor die nächste Datei aufgeht. Die Lenkstunden werden freigegeben und nicht gefittet. Die späteren Stunden kommen danach, einmal, nur in die Prüfung. Spec für diesen Lauf ist fest: wenige Spalten, ein Fenster, ein S.

Eine künstliche Uhr beendet den Schritt nicht. Drei aufeinanderfolgende Stunden reichen für den Beweis: eine Lernstunde, eine Lenkstunde, eine spätere Stunde, mindestens zwei Symbole. Die mittlere Datei darf den Fit nicht erreichen, und die Naht zwischen zwei Dateien muss im Ring liegen. Zweihundert Stunden prüfen dieselbe Grenze noch einmal. Sie machen den Kopf nicht wahr.

Fertig, wenn diese zwei Zahlen von diesen Dateien stehen und ein Test zeigt, dass eine spätere Stunde den Fit nicht gesehen hat. Der Schritt wird erst dann committed.

## 2. Lage

`fit/coder.py` als kurze Abbildung, `fit/gate.py`, `fit/loss.py`. Der zweite Term zieht Fenster gleicher Form zusammen. Der Kopf liest den Vektor. Der Coder gibt die Abstände nicht aus.

Der Coder dieses Schritts ist die kurze Abbildung. Dieselbe Prüfung läuft daneben mit einem xLSTM-Coder auf einem langen Fenster. Beide Zahlen kommen von dieser GPU. Läuft die lange Zelle nicht, verlässt sie den Plan.

Fertig, wenn beide Zahlen auf den späteren Stunden neben der Zahl aus Schritt 1 stehen und ein Test zeigt, dass die spätere Stunde den Fit nicht gesehen hat.

## 3. Rückmeldung

`proto/assign.py`, `fit/project.py`, `exam/report.py`, `store.py`, `write/spec.py`.

Die Prototypen entstehen auf den Lernstunden. Der Projektor lernt die Kennung. Der Fehler je Nachbarschaft wird auf den Lenkstunden geschrieben und nicht gelernt. Das Schreiben liest den Speicher und gibt einen Spec zurück, ohne Sprachmodell. Ein Sprachmodell ersetzt diesen Schreiber, wenn die Meldung feststeht: die Kennung, der Fehler und, wenn der Schreiber einen Vektor annimmt, der Vektor. Ein Training dieses Modells gehört nicht zu diesem Bau. Das Schreiben liest die nächste Kerze nicht.

Das Fenster steht im Spec. Sind beide Speicher leer, gibt der Schreiber den freien Spec zurück: Fenster 32, S 16, die kurze Abbildung und die drei Spalten aus Schritt 1. Die Prototypen sind vier. Die Meldung an diesen Schreiber ist die Kennung und der Fehler auf den Lenkstunden. Den projizierten Vektor liest er nicht. Liegt der größte Fehler über dem Pinball des Medians auf denselben Lenkzeilen, nennt die nächste Runde Fenster 128 und den Zustand. Auf dem Median und darunter bleibt es bei Fenster 32 und der kurzen Abbildung. Eine andere Länge nennt erst ein späterer Spec.

Fertig, wenn eine zweite Runde nur aus den Speichern kommt.

## 4. Weite

`width/model.py`, `width/catboost.py`, `width/offset.py`.

CatBoost fittet das obere Quantil auf den Merkmalen aus Schritt 1. MAPIE setzt den Aufschlag auf den Lenkstunden und friert ihn ein. Die Deckung wird einmal gelesen und wählt den Median nicht neu.

`width/linear.py` liegt erst, wenn die Zeile `Weite` in `MESSUNGEN.md` läuft.

Fertig, wenn die Deckung eine eigene Zahl neben dem Pinball des Medians ist.

## 5. Danach

`search/need.py`, `search/find.py`, `quote/check.py`, `live/step.py`.

Gebraucht streicht Stücke und fittet gedeckelte Teilmengen neu. Er behält nicht. Finden nimmt ein Stück aus dem Speicher und lässt die Suche K mal neu laufen. K setzt der Start. Die Quote liest die eingefrorene Weite auf dem behaltenen Stand und fragt, ob sie eine Maker-Quote gewesen wäre. Sie bewegt den Median nicht und fittet nicht. Das Live lässt den eingefrorenen Stand auf dem nächsten Schluss laufen. Eine geschlossene Kerze bewegt die Gewichte nicht.

Diese Dateien entstehen hier, wenn der Stand aus Schritt 1 eine Zahl hat und die Schritte davor stehen. Der Zustand aus NX-AI/xlstm kommt in `fit/coder.py`, wenn ein Spec ein langes X nennt und der ganze Stand damit die späteren Stunden schlägt.

Die offenen Vergleiche bleiben in `MESSUNGEN.md`. Ein Schritt hier entscheidet sie nicht.
