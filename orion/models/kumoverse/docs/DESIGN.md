# Design

Die Fähigkeiten stehen in `ARCHITECTURE.md`. Hier steht die Reihenfolge.

## 1. Zusammenbringen

Dieselbe geschlossene Kerze geht in alle vier Urteile. Der Kopf sieht nur ihre Ausgaben und die zwei Abstände der Lernstunden. Er gibt die zwei Mediane. Die Bibliotheken bleiben in ihren Paketen. Kumoverse importiert Nova nicht.

Der erste Lauf fittet unsere Kerzen nicht. Er zeigt, dass die vier Ausgaben an demselben Schluss ankommen und dass eine spätere Stunde den Kopf nicht gesehen hat.

Ein Symbol beginnt am ersten Schluss, an dem 512 eigene Kerzen abgeschlossen sind. Tabular bekommt 216 Spalten und 256 beschriftete Vorgänger desselben Symbols, je Abstand ein Durchlauf. 256 ist der veröffentlichte Default, die Datei sagt, dass der passende Wert von den Daten abhängt. Forecast bekommt diese 512 Kerzen des Schlusses und gibt den ersten Schritt in Ticks zurück, `(Prognose − Schluss) * 1e12 / Tick`. Relational bekommt die Kerzen aller Symbole als Tabelle im CPU-Speicher. NVIDIAs Sampler `pyg-lib` zieht je Exemplar die jüngsten Nachbarn bis zu dessen Zeit. Kontext `FAST`, 1 000 jüngste Exemplare, Decke 10 000, `num_neighbors=[32, 32]`, 20 Lags, `fit` dann `predict` in Losen von 1 000, fp16. Schema und Quellen stehen in `ARCHITECTURE.md`. `pyg-lib` liegt in `.venv-kumoverse`, die Umgebung erbt Torch aus dem Image. Der Lauf startet mit `.venv-kumoverse/bin/python`. Anomaly bekommt die letzten 100 Kerzen, lädt das Modell einmal und gibt den Fehler des letzten Schritts zurück. Die Fenster aller Symbole laufen gestapelt in Losen von 32. Den Schwellwert liest es nicht. Es schreibt jeden Fehler, bevor das nächste Symbol kommt.

Ein Korrekturlauf schneidet die Symbolzahl, schreibt den Schnitt ins Log und ersetzt die volle Zeile nicht. Die Historie bleibt das Fenster von 512 Kerzen. Kürzer bricht Forecast.

Der Code der Quellen liegt unter `mirrors/`. `weights/published` ist die Veröffentlichung, `weights/trained` der Ort eines eigenen Laufs. Die Pins stehen in `pins.toml`. Git enthält die Spiegel und die Gewichte nicht.

## Ordner

```
kumoverse/
  pins.toml          Commit und Gewicht der vier Veröffentlichungen
  tabular/           Adapter. Dieser Lauf liest published/. trained/ ist der spätere Ort
  forecast/          Adapter. Dieser Lauf liest published/. Eigene Umgebung
  relational/        Adapter. Dieser Lauf liest published/. trained/ ist der spätere Ort
  anomaly/           Adapter. Dieser Lauf liest published/. Eigene Umgebung
  head/              Erster Lauf. Die zwei Mediane sind q500 von Tabular
  stack/             Nächster Kopf, der Stacker. Ordner entsteht mit diesem Bau
  run/               Ein Schluss in die vier, eine Zeile, kein Checkpoint
  weights/published  Veröffentlichung. Ein Update ersetzt sie
  weights/trained    Eigener Lauf. Ein Update fasst sie nicht an
  mirrors/           NVIDIA-Bäume. Adapter schreiben hier nicht
  docs/              ARCHITECTURE.md und diese Datei
```

Git enthält `mirrors/` und `weights/` nicht. Die Bytes von `weights/` liegen auf dieser Maschine, die Ordner hier sind Verweise.

## Module

Ein Modul ist eine Datei unter `orion/models/kumoverse/`. `stack/` ist ein eigener Ordner neben `tabular/`, nicht darin. Die Pakete `head` und `run` haben kein `__init__` mit Inhalt. Forecast und Anomaly laufen in getrennten Prozessen, weil beide `sdk` exportieren. Pfade von `stack/` gibt es erst mit diesem Bau.

| Modul | Pfad | Einstieg | Tut |
| --- | --- | --- | --- |
| `tabular` | `tabular/__init__.py` | `PUBLISHED`, `TRAINED`, `MIRROR` | Zeigt auf Veröffentlichung, eigenen Lauf und `mirrors/structured-data-models`. Schreibt den Spiegel nicht. |
| `tabular.read` | `tabular/read.py` | `quantiles` | 216 Spalten, 256 Vorgänger, ein Abstand je Aufruf. Gibt `q500`. |
| `forecast` | `forecast/__init__.py` | `PUBLISHED`, `TRAINED`, `MIRROR` | Zeigt auf seine Gewichte und `mirrors/Kumo-TS/Kumo-Forecast`. |
| `forecast.read` | `forecast/read.py` | `steps` | 512 Schlüsse. Gibt den ersten Schritt in Ticks. |
| `forecast.once` | `forecast/once.py` | Skript | Eigener Prozess. Liest die Tafel, schreibt den Schritt. |
| `relational` | `relational/__init__.py` | `PUBLISHED`, `TRAINED`, `MIRROR` | Eigener Ordner. Derselbe Spiegel wie Tabular, `mirrors/structured-data-models`. |
| `relational.read` | `relational/read.py` | `anchor_count`, `quantiles` | Kerzen als `RelationalData` auf der CPU. `pyg-lib` zieht `[32, 32]` bis zur Zeit des Exemplars. `FAST` 1 000, 20 Lags. `fit`, dann `predict` in Losen. Loggt die GPU-Spitze. Gibt `q500`. |
| `relational.once` | `relational/once.py` | Skript | Eigener Prozess. Schreibt die zwei Mediane. Hat die Tafel `group`, fittet es je Schluss und sichert nach jedem Schluss. |
| `anomaly` | `anomaly/__init__.py` | `PUBLISHED`, `TRAINED`, `MIRROR` | Zeigt auf seine Gewichte und `mirrors/Kumo-TS/Kumo-Anomaly`. |
| `anomaly.read` | `anomaly/read.py` | `errors` | Lädt das Modell einmal. Letzte 100 Kerzen, je Symbol durch NVIDIAs `InferenceData` normiert. Die Fenster aller Symbole laufen in Losen von 32 über `get_dataloader_from_windows`, den Weg des Mehr-GPU-Pfads im SDK. Jedes Fenster hat Seed 42, sein Fehler hängt nicht vom Los ab. Einzeln und im Los weichen um höchstens 1e-4 ab. 4,3 s statt 8 s je Symbol. |
| `anomaly.once` | `anomaly/once.py` | Skript | Eigener Prozess. Schreibt den Fehler. |
| `head.join` | `head/join.py` | `medians`, `pinball` | Erster Lauf. Die zwei Mediane sind die von Tabular. Pinball bei 0,5. |
| `run.panel` | `run/panel.py` | `build`, `build_closes` | Baut aus den Stunden die Zeile für alle vier. `build_closes` baut sie für viele Schlüsse. |
| `run.first` | `run/first.py` | `main` | Ruft die vier, schreibt die Zeile. Ein Korrekturlauf schneidet die Symbole und loggt den Schnitt. Speichert keinen Checkpoint. |
| `run.rows` | `run/rows.py` | `main` | Zehn Stunden, vier Schlüsse je Stunde, dieselben 32 Symbole. Eine Zeile je Schluss und Symbol, mit Label. Tabular, Forecast und Anomaly lesen alle Zeilen in einem Durchgang, Relational fittet je Schluss. Tabular und Relational geben q250, q500, q750. Schreibt `audit.json`: Pinball gegen die Basis, Richtung des Forecast-Schritts, Rang des Anomaly-Fehlers gegen die nächste Spanne. Die Zeilen sind die ersten für `stack/`. Speichert keinen Checkpoint. |
| `stack.rows` | `stack/rows.py` | noch nicht da | Eine Zeile je Schluss und Symbol aus den Ausgaben der vier und der Lage. Nur Eingaben, die das Label nicht kennen. |
| `stack.fit` | `stack/fit.py` | noch nicht da | Ein zweiter Tabular-Aufruf, LightGBM oder CatBoost, später ein PyTorch-Gate. Je Abstand auf Pinball bei 0,5. Nur Lernstunden. Begründung in Abschnitt 2. |
| `stack.read` | `stack/read.py` | noch nicht da | Gibt die zwei Mediane des Siegers. Gewinnt keiner gegen Tabular allein, bleibt `q500` von Tabular. |

## 2. Stacker

Der Stacker wird gebaut, wenn die vier Ausgaben an demselben Schluss stehen und Tabular und Relational einen Checkpoint unter `trained/` haben, soweit ihr Paket einen Gewichtslauf hat. Forecast und Anomaly bleiben auf `published/`, solange ihrer keinen hat.

Jedes der vier liefert, wofür es gebaut ist. Nur Tabular und Relational liefern Hoch und Tief. Darum wählt `stack/` keinen Experten, sondern lernt die zwei Abstände direkt. Die Eingabe ist `q500` und die Quantilbreite von Tabular und Relational, der Forecast-Schritt, der Anomaly-Fehler und wenige Merkmale der Lage. Es treten an: ein zweiter, getrennter Tabular-Aufruf ohne Anpassung am Modell, LightGBM oder CatBoost mit Quantil-Verlust, und ein kleines PyTorch-Gate, sobald die Zeilen reichen. XGBoost tritt nicht an, es liegt auf TabArena hinter allen dreien. Gegner ist Tabular allein. Gelernt wird nur auf Lernstunden, die das Training der vier nicht gesehen hat. Die spätere Stunde wählt den Stacker nicht. Schlägt keiner Tabular allein, fällt `stack/` weg und die Zahl bleibt `q500`. Kein Reinforcement Learning. Quellen in `ARCHITECTURE.md`.

Diese Zahl ist die Kumoverse-Zahl. Sie wird später eine Eingabe des PyTorch-Stands. Der Stand behält sie nur, wenn sein eigener Pinball fällt. Causilo wird gegen diese Zahl geprüft, nicht gegen den Stand.

## 3. Trainieren

Erst wenn dieser Lauf eine Zahl hat, bewegen unsere Lernstunden Gewichte. Das Ergebnis liegt unter `trained/<urteil>/`. `published/` bleibt die Veröffentlichung. Tabular und Relational über `kumo-engine`. Forecast und Anomaly nur, wenn ihr Paket einen Gewichtslauf hat. Sonst bleibt `published/` geladen, und nur ihre Ausgabe geht in den Kopf.

Die späteren Stunden werden einmal gelesen. Sie speichern kein `best`. Ein Gleichstand behält nicht. Behalten gilt nur, wenn jedes Symbol streng unter seiner eigenen Basis aus den Lernstunden liegt.

## Zeit

Die Hürde bis die Maker-Order liegt gehört zur Prüfung. Ingress rechnet sie nicht um und speichert sie nicht.

110 bis 130 ms ist keine Messung in den Learnings. Es ist die genannte technische Hürde für das Legen der Order. `orion/docs/learnings/candle-extreme-gate.md` zählt, ob Hoch oder Tief 120, 150 oder 300 ms nach Kerzenbeginn schon gedruckt sind. Die Datei sagt, das sei keine Order.

Gemessen am 2026-11-26 gegen 17:50 UTC auf eu-cz-1, Uhr der Börse gegen Uhr der Börse, `recv_ms` draußen: ein Deal ist beim Absenden im Median 3 ms nach `cts` gestempelt, das inkrementelle Buch 8 ms. Die bis zu 200 ms, die eine Buchänderung auf den nächsten Push wartet, stehen in `ts − cts` nicht. Tokio verkürzt den Weg. Den Push-Takt und die Hürde der Order verkürzt es nicht.

Der Zeitraum der Prüfung beginnt, wenn die Order liegen kann. Die Hürde ist ein Parameter dieses Zeitraums, kein Raster der Daten.

## Prüfung

Der Score des Laufs ist der Pinball bei 0,5 jedes Abstands. Ein kleinerer Pinball ist keine Order und kein Fill. Die Begründung des Medians gegen den Mittelwert, der Ausschluss von 0,8 und der CRPS stehen in `ARCHITECTURE.md` als Meinung, nicht als Gesetz.

## Draußen

Die Schritte 2 bis 72 sind nicht das Label. `context_df` mischt alte Fenster in den Forecast und bleibt aus. Eine Marke 0 oder 1 ist nicht der Abstand. Eine von Hand gesetzte Nachbarschaftsgruppe gibt es nicht. Ein leeres Modul vor dem ersten Lauf ist keine Planung.
