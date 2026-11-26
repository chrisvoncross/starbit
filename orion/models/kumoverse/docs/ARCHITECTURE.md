# Architecture

Kumoverse schätzt dieselbe Aufgabe wie Nova (`orion/models/nova/docs/zielbild.md`). Am Schluss einer Kerze die zwei Abstände der nächsten Kerze, `(nächstes Hoch − Schluss) / Tick` und `(Schluss − nächstes Tief) / Tick`. Abgelesen werden die zwei Mediane, `q500` je Abstand. Die Zahl des Laufs ist der Pinball bei 0,5 je Abstand. Kumoverse ist nicht Nova. Es tritt später neben den PyTorch-Stand, wenn es auf den späteren Stunden je Symbol unter der blinden Schätzung liegt.

Meinung aus der Score-Literatur, kein Gesetz. Der Median ist die Punktvorhersage unter absolutem Fehler. Ein einzelner Docht zieht den Mittelwert nach oben. 0,8 ist keine bessere Mitte. CRPS bewertet die ganze Kurve aus 999 Quantilen. Auch dann bleiben die abgelesenen Hochs und Tiefs die zwei Mediane.

Vier Urteile, ein Durchlauf. Kein Modell gibt das Hoch und das Tief allein aus. Der Kopf liest die vier und nennt die zwei Mediane.

Tabular ist In-Context-Lernen und hat ein Ziel je Durchlauf. Die zwei Abstände sind zwei Durchläufe. Der Kontext sind 256 beschriftete vergangene Zeilen desselben Symbols, die Abfrage ist die Zeile dieses Schlusses. 256 ist die Kontextlänge im veröffentlichten Feintuning-Beispiel, kein Optimum. Die Zeile hat 216 Spalten. Das Vortraining nennt bis zu 60 000 Zeilen und etwa 100 Spalten. Ein Schätzer trägt bis zu 500 Spalten, damit passt die Breite in einen Schätzer. Gelesen wird `q500`, nicht der Mittelwert der 999 Quantile.

Forecast liest 512 abgeschlossene 15-Sekunden-Kerzen des Schlusses. `seq_len` bleibt 512, weil `moment_head_512` darauf gebaut ist. `model_horizon` bleibt 72. Der Kopf liest den ersten Schritt, die Änderung des Schlusses in Ticks. Der erste Schritt ist die nächste Kerze. Die Schritte 2 bis 72 sind spätere Kerzen und nicht dieses Label. Ein positiver Schritt hebt den Hoch-Abstand und senkt den Tief-Abstand. Es wird kein `context_df` übergeben.

Relational hält die Historie im CPU-Speicher, nicht auf der GPU. In den Forward geht eine Stichprobe. So beschreibt es KumoRFM-2, arXiv 2604.12596: die Historie bleibt in der Datenbank oder in einem speichergemappten Graphen, eine kleine Zahl Kontextexemplare reicht. Die Reihenfolge folgt NVIDIAs Benchmark im Spiegel, `benchmark/relational/relarena/kumo_relational.py`: `RelationalData` auf der CPU, ein zeitlicher Sampler, `fit` auf dem gezogenen Kontext, `predict` in Losen, fp16.

Das Schema hat drei Tabellen. `candles` ist eine Zeile je Symbol und Kerze, mit den 216 Spalten und der Zeit. `symbols` ist eine Zeile je Symbol. `closes` ist eine Zeile je Schluss. `candles` zeigt auf beide. Ein Exemplar ist die Kerze eines Symbols an einem Schluss, mit dem realisierten Abstand und den 20 vorigen Abständen desselben Symbols. 20 sind die Lags in NVIDIAs Benchmark. Der Sampler ist `pyg-lib` mit `temporal_strategy="last"`. Er nimmt nur Kerzen, deren Zeit nicht nach dem Exemplar liegt. Erster Hop: das Symbol und der Schluss. Zweiter Hop: die 32 jüngsten Kerzen dieses Symbols und bis zu 32 Kerzen anderer Symbole am selben Schluss. Welche Symbole das sind, wählt der Sampler, nicht wir.

Der Kontext ist `FAST`, die 1 000 jüngsten beschrifteten Exemplare. Die Decke ist 10 000. Beides steht in NVIDIAs Konfiguration von Kumo Relational. NVIDIAs Benchmark nimmt für Regression bis 20 000 und sucht die Nachbarn über 0, 8 und 64. `num_neighbors=[32, 32]` ist der Wert im Listing der Arbeit, kein Optimum. Die Abfragen gehen in Losen von höchstens 1 000, die Grenze je Aufruf in NVIDIAs Konfiguration. Wie viel auf 24 GiB passt, misst NVIDIA nur je Workload. Der Lauf loggt deshalb die Spitze. Ein Symbol kommt erst in den gemeinsamen Lauf, wenn es 512 eigene abgeschlossene Kerzen hat.

Quellen: https://arxiv.org/abs/2604.12596, https://docs.nvidia.com/sdgm/client/kumo-relational/user-guide/configure-and-scale/configuration, https://docs.nvidia.com/sdgm/rfm/configuration, https://docs.nvidia.com/sdgm/structured-data-models/gpu-sizing.

Anomaly liest ein Fenster der Länge 100, das an diesem Schluss endet. 100 steht in `curriculum_medium.yaml` als `window_length`. Die nächste Kerze liegt nicht darin. In den Kopf geht der Rekonstruktionsfehler des letzten Schritts. Er kann beide Abstände weiter machen. Die Seite wählt er nicht. Die Marke 0 oder 1 bleibt draußen. Ob der Fehler über `range_pct`, Garman-Klass und Parkinson hinaus etwas sagt, ist offen. Forecast und Anomaly sind bei NVIDIA als Forschung geführt.

Die vier werden nicht als ein Netz trainiert. Jedes liefert, wofür es gebaut ist. Tabular und Relational liefern die zwei Abstände. Forecast liefert den Schritt des Schlusses. Anomaly liefert den Rekonstruktionsfehler. Nur zwei liefern also Hoch und Tief. Ein Router, der je Schluss einen Experten wählt und dessen Quantile mischt, wie TimeRouter (arXiv 2606.11625), passt darum nicht. Forecast und Anomaly sind keine Experten zum Wählen, sondern Merkmale.

Der nächste Kopf ist ein Stacker. Er lernt die zwei Abstände direkt, auf Pinball bei 0,5. Die Eingabe je Schluss und Symbol ist `q500` und die Quantilbreite von Tabular und Relational, der Forecast-Schritt, der Anomaly-Fehler und wenige Merkmale der Lage, etwa die jüngste Spanne und die Uhrzeit. Mit der Lage ändert sich, wem er traut. Ein festes Gewicht je Experte ist es nicht. Die Eingaben eines Lernschlusses kennen dessen Label nicht. Nach einem Training der vier lernt der Stacker auf Lernstunden, die ihr Training nicht gesehen hat.

Gelernte Kombination schlägt einfaches Mitteln und die Wahl des besten Modells über 50 Datensätze, arXiv 2511.15350. FFORMA (Montero-Manso u. a. 2020) kombiniert mit XGBoost. Datadog kombiniert 2026 zehn Foundation-Modelle so, Toto 2.0. Drei Stacker treten an:

1. Ein zweiter, getrennter Aufruf von Kumo Tabular. Die Spalten sind die Eingabe oben, der Kontext sind frühere Zeilen mit ihrem Abstand. Am Modell wird nichts angepasst. NVIDIA führt Tabular als Ersatz für XGBoost.
2. LightGBM oder CatBoost mit Quantil-Verlust bei 0,5.
3. Ein kleines PyTorch-Netz als Gate. Es gibt je Lage Gewichte für Tabular und Relational aus und eine Korrektur aus Forecast und Anomaly. Gelernt wird auf Pinball. Es tritt erst an, wenn die Zeilen dafür reichen.

Der Grund ist TabArena 2026, 51 Datensätze, Elo. TabPFN-3 1673, TabICLv2 1596, RealMLP getunt 1513, TabM 1447, LightGBM 1433, CatBoost 1417, XGBoost 1375. Auf kleinen Datensätzen führen die Foundation-Modelle weiter. XGBoost tritt darum nicht an. Kleine Netze schlagen Bäume dort nur getunt und ensembliert. Eine Zeile des Stackers kostet die Rechnung aller vier, Anomaly allein 4,3 s je Symbol und Schluss. Es werden Tausende Zeilen, nicht Millionen. Das spricht für den ersten Stacker. Gemessen ist es nicht. Weiteres Ensembling über ein starkes Tabellen-Foundation-Modell bleibt oft im Rauschen, arXiv 2605.18696. Schlägt kein Stacker Tabular allein, bleibt die Zahl `q500` von Tabular.

Reinforcement Learning ist der Stacker nicht. Die Vorhersage ändert die nächste Kerze nicht, und jede Kerze liefert ihr Label. Der Pinball wird darum direkt gelernt. Causilo ist kein Stacker und bleibt der Gegner der Kumoverse-Zahl.

Die Ausgabe des Stackers ist die Kumoverse-Zahl. Sie geht später als Eingabe in den PyTorch-Stand, neben dessen eigenen Spalten. Sie bleibt dort nur, wenn der Pinball des Stands fällt. xLSTM sitzt in diesem Stand, nicht im Stacker. Getrennt wird gebaut und gewertet, damit ein Urteil, dessen Wegfall den Pinball nicht verschlechtert, draußen bleibt.

Die erste Rechnung liest `published/`. Ein Training auf unseren Kerzen schreibt danach nach `trained/` und lässt `published/` stehen. Die späteren Stunden wählen den Checkpoint nicht.

Code und Gewichte liegen auf dieser Maschine, nicht im Git. `pins.toml` nennt den Commit. Die Adapter fassen den NVIDIA-Baum nicht an. Ein Update bewegt den Pin.
