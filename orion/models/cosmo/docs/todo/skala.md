# Die Skala

`patches` skaliert jede Reihe aus den verschiedenen Werten der letzten 5 Minuten bis zum Stempel. Ein wiederholter Stempel zählt einmal. Ältere Drucke bleiben im Blick und liegen auf dieser Skala. Eine Form, die zwei davon auf 8 Stellen zusammenlegt, wird nicht genommen. Unter den übrigen gewinnt der kleinere Gipfel, auch ein zweites `asinh`, wenn es das tut. Gleitkomma-Staub auf einem flachen Preis bleibt flach. Brüchig wird erst ab 1000 Punkten geprüft.

Gemessen in `orion/models/cosmo/scripts/scale/protocol.md`, Schritt 8, Cache [1796820060168, 1796831942282). 39 Fenster, auf 8 Stellen keine Kollision, 1620 von 1620 Halteminuten verschieden, Gipfelverhältnis mindestens 0,1. Die 5 Minuten stehen, weil der kürzere Rückblick die nächste Minute öfter im alten Band hielt als der ganze Vorspann.

`net.see` legt den Blick als `float32` ab. `look` startet mit Bias Einsen. Eine Uhr ist vier Drucke, Fenster 0,256 s. `depth_bid`, `depth_ask`, die beiden Größen und `depth_version` ebenso, Fenster 256 mal die kleinste Lücke im Fit. Ein Schritt dieser Lücke ist 0,015625 im ersten Kanal. Auf dem Gitter liegt das mindestens 0,0022 im Schlüssel auseinander, Schritt 20. Der lauteste alte Druck liegt bei 2089. Gleich laut auf dem ganzen Band ist das nicht. Nach Schritt 26 bis 28 hält `deal_size` eine Stellen-Form und ist nicht eingebaut. `ticker_hold_vol`, `funding`, `ticker_funding_rate` und `ticker_high_24` haben keine Form, die über die Schnitte hält. Flache Lagen bleiben verschieden laut. Dieselbe Zahl bekommt nach fünf Minuten andere Kanäle.

Offen bleibt auch: die Form wird jedes Fenster neu gerechnet. Flache Zahlen bleiben ungleich laut, von 0 bis etwa 29. Eine einzelne 10 und eine einzelne 20 bleiben verschieden.

Quellen, auf anderen Daten, nicht als Beleg für dieses Band:

- Kim et al., Reversible Instance Normalization, 2022. https://openreview.net/forum?id=cGDAkQo1C0p
- Vergleich der Fensterskalen. https://arxiv.org/html/2512.02833v2
- R²-IN und der feste Faktor 1,4826. https://arxiv.org/html/2510.04667
- NoRIN. δ und ε werden dort am Vorhersageverlust gesucht. https://arxiv.org/html/2605.10823
- SAN, eine Statistik über die ganze Instanz ist zu grob. Liu, Wu, Wang, NeurIPS 2023.

Zone ist ein Wort und hat keine Skala. Contract hat keine gemessene Verspätung. `run` startet den Strom nicht.
