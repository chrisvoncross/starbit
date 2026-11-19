# Design

Die Fähigkeiten stehen in `ARCHITECTURE.md`. Hier steht die Reihenfolge.

## 1. Zusammenbringen

Dieselbe geschlossene Kerze geht in alle vier Urteile. Der Kopf sieht nur ihre Ausgaben und die zwei Abstände der Lernstunden. Er gibt den Median und, als offenen Start, die Höhe 0,8. Die Bibliotheken bleiben in ihren Paketen. Kumoverse importiert Nova nicht.

Der erste Lauf fittet unsere Kerzen nicht. Er zeigt, dass die vier Ausgaben an demselben Schluss ankommen und dass eine spätere Stunde den Kopf nicht gesehen hat.

Der Code der Quellen liegt unter `mirrors/`. `weights/published` ist die Veröffentlichung, `weights/trained` der Ort eines eigenen Laufs. Die vier Adapter liegen daneben: `tabular/`, `relational/`, `forecast/`, `anomaly/`. Die Pins stehen in `pins.toml`. Git enthält die Spiegel und die Gewichte nicht.

## 2. Trainieren

Erst wenn dieser Lauf eine Zahl hat, bewegen unsere Lernstunden Gewichte. Das Ergebnis liegt unter `trained/<urteil>/`. `published/` bleibt die Veröffentlichung. Tabular und, falls die Verknüpfung trägt, Relational über `kumo-engine`. Forecast und Anomaly nur, wenn ihr Paket einen Gewichtslauf hat. Sonst bleibt `published/` geladen, und nur die Ausgabe geht in den Kopf.

Die späteren Stunden werden einmal gelesen. Sie speichern kein `best`. Ein Gleichstand behält nicht. Behalten gilt nur, wenn jedes Symbol streng unter seiner eigenen Basis aus den Lernstunden liegt.

## Prüfung

Der Score ist der Pinball jeder genannten Höhe. Ein kleinerer Pinball ist keine Order und kein Fill. Ein zweiseitiges Intervall ist diese Prüfung nicht.

## Draußen

Ein Pfad über 72 Schritte ist nicht das Label. Eine Markierung ohne Höhe ist nicht der Abstand. Ein leeres Modul vor dem ersten Lauf ist keine Planung.
