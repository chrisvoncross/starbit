# Befunde

Festgehalten am 2026-11-18. Ein Befund ist ein Fehler im Lauf des Kopfes und die Änderung, die ihn schließt. Die Zahl steht am Ende.

## Die Rolle ist der Schluss

Der Feed schreibt auf die Zeile die Stunde der Kerze, die gerade ankommt. Das ist die Antwort. Der Schluss, an dem die Zeile genommen wird, liegt schon im Ring.

Damit fiel die letzte Zeile der Lernstunde in die Lenkstunde und kam nicht in den Fit. Die letzte Zeile der Lenkstunde kam in die Prüfung.

`close_hour` ist die Stunde dieses Schlusses. `hour` bleibt die Datei der nächsten Kerze, der Ingress zählt daran weiter. Fit und Prüfung lesen `close_hour`.

## Eine volle Stunde hat 240 Kerzen

`2026-09-28T16` hat 21 Kerzen je Symbol. Der Beweis verlangt eine Stunde. `prove` bricht ab, wenn ein Symbol unter 200 Kerzen bleibt.

Der Lauf ist `2026-10-07T00`, `T01`, `T02`.

## Die Skala kommt aus dem Preis

`log_return` und `range_pct` sind Verhältnisse. Ohne Preiskanal bleibt die Skala 1, und der Kopf sagt rohe Ticks. Symbol 130 und Symbol 1 haben die Ticks 0.1 und 0.0001.

Der Spec dieses Laufs ist `log_return` als Verhältnis, `vwap` als Preis, `trade_count` als Stückzahl. Die Skala ist Median und MAD der Vwap-Ticks auf den letzten 16 Kerzen. Das Fenster ist 32. `read_hour` bekommt die zwei Symbole als Scan-Prädikat, vor dem Dekodieren.

## Eine Stimme im Fit

Die Prüfung ist der Pinball je Symbol, dann der ungewichtete Mittelwert. Der Fit nahm den Mittelwert über die Zeilen. Die größeren Tick-Abstände zogen den Gradienten.

Jede Zeile wiegt `1 / Anzahl ihres Symbols`. Der Fit minimiert dieselbe Stimme, die behält oder verwirft.

## Der Median ist der Start

Die Ausgabe ist die normalisierte Zahl mal die Skala. Darin liegt keine Konstante in Ticks. Der Median, gegen den gezählt wird, ist eine Konstante in Ticks. Der Kopf lag auf den Lernstunden über dieser Basis, bevor er die Prüfung sah.

Der Fit setzt die zwei Abstände auf den gewichteten Median und die lineare Abbildung auf null. Die Lernrate ist `1e-2` geteilt durch die mittlere Skala. Ein Schritt bleibt nur, wenn er die Lernstimme um mindestens `1e-4` senkt. Sonst bleibt der Median stehen.

## Zahl

Symbole 130 und 1. Ticks 0.1 und 0.0001, gelesen aus `2026-10-07T00`. Drei Dateien geöffnet und freigegeben. Der Fit sah nur Stunde 0. 480 Lenkzeilen blieben draußen. Die Naht ist die erste Kerze von `2026-10-07T01`.

Vierzig Schritte haben die Lernstimme nicht gesenkt. Lernstimme und Lernbasis sind beide 8.393229166666666.

| | Pinball |
| --- | --- |
| Kopf | 55.67991631799163 |
| Median der Lernstunde | 55.67991631799163 |
| Behalten | nein |

Ein Gleichstand behält nicht. Die drei Spalten haben auf dieser Uhr nichts unter den Median gedrückt. Auf der späteren Stunde liegt der Median von Symbol 130 bei etwa 112 Ticks, der mitgegebene Median der Lernstunde bei 1 Tick. Die Stimme ist der Mittelwert aus 1.518 (Symbol 1) und 109.842 (Symbol 130).

## Die dünne Zeile ist zu

Coder, langes Fenster, Schreiber und Weite haben auf denselben drei Spalten und derselben einen Lernstunde dieselbe Prüfung gesehen. Der Kopf hat den Median wiederhergestellt. Die gedruckte Zahl der späteren Stunde ist dieser Median, mehrfach gewertet. Die Weite hat daneben eine Deckung geschrieben und das genannte Quantil 0,8 nicht getroffen. Ein weiteres Log dieser Läufe deckt keinen neuen Fehler auf.

## Die volle Zeile, ein Tag

`2026-10-07T00` bis `T15` lernen, `T16` bis `T23` prüfen. Symbole 130 und 1. Eine Kerze, 216 Spalten. CatBoost `MultiQuantile` 0,5 und 0,8. 7680 Lernzeilen, 3838 spätere Zeilen. Die Fit-Stunden sind 0 bis 15. Die Bäume stehen bei 151 und 128. MAPIE ist nicht im Lauf.

Die Stimme ist der Pinball je Symbol, dann der ungewichtete Mittelwert. Die blinde Schätzung ist das Quantil der Lernabstände desselben Symbols.

| | 0,5 Modell | 0,5 blind | 0,8 Modell | 0,8 blind | Deckung 0,5 | Deckung 0,8 |
| --- | --- | --- | --- | --- | --- | --- |
| Stimme | 13.316677005959777 | 14.870831162063862 | 14.831185525579857 | 17.259994788954323 | 0.5412975508077124 | 0.8030224075039083 |
| Symbol 1 | 0.5398640217914861 | 0.6588066701407026 | 0.506649394716106 | 0.45779051589368935 | 0.5117248566961959 | 0.8058884835852006 |
| Symbol 130 | 26.093489990128067 | 29.08285565398702 | 29.155721656443607 | 34.062199062014955 | 0.5708702449192288 | 0.800156331422616 |

Die Stimme in Ticks liegt auf beiden Quantilen unter der blinden Schätzung. Symbol 1 liegt beim Quantil 0,8 über seiner eigenen blinden Schätzung. Das Verhältnis Pinball zu eigener Basis ist 0.8194574315347875 und 1.106727590734455 für Symbol 1, 0.8972120998218022 und 0.8559553540087524 für Symbol 130. Der Mittelwert dieser Verhältnisse ist 0.8583347656782948 und 0.9813414723716036. Die Deckung bei 0,8 sitzt auf dem Niveau. Die Deckung bei 0,5 liegt darüber. Ein Aufschlag, der die Deckung nach oben schiebt, korrigiert das nicht. Er ist nicht gesetzt. Der Schnitt ist ein Kalendertag.

## Dieselbe Rechnung am 15. Oktober

`2026-10-15T00` bis `T15` lernen, `T16` bis `T23` prüfen. Dieselben Symbole, dieselbe Zeile, neu gefittet. 7680 Lernzeilen, 3838 spätere Zeilen. Fit-Stunden 0 bis 15. Bäume 140 und 143.

| | 0,5 Modell | 0,5 blind | 0,8 Modell | 0,8 blind | Deckung 0,5 | Deckung 0,8 |
| --- | --- | --- | --- | --- | --- | --- |
| Stimme in Ticks | 17.685553690596482 | 21.490326993225995 | 17.741838866897616 | 23.700307451795304 | 0.5299635226680562 | 0.7678478374153205 |
| Symbol 1 | 1.0669599716545477 | 0.683168316831686 | 0.7725023026031842 | 0.4863470557582256 | 0.3822303282959875 | 0.6657113079729026 |
| Symbol 130 | 34.304147409538416 | 42.29748566962031 | 34.711175431192046 | 46.914267847832384 | 0.677696717040125 | 0.8699843668577384 |

Die Stimme in Ticks liegt wieder darunter. Das Verhältnis zur eigenen Basis liegt für die Stimme bei 1.18640147346555 und 1.164130952091235, also darüber. Symbol 130 bleibt auf beiden Quantilen darunter, Verhältnisse 0.8110209594367682 und 0.7398852635573174. Symbol 1 liegt auf beiden darüber, Verhältnisse 1.5617819874943315 und 1.5883766406251527. Seine Deckung ist 0.382 und 0.666.

Zwei Tage zeigen dasselbe Bild. Symbol 130 schlägt die blinde Schätzung. Symbol 1 nicht. Der Mittelwert der Tick-Pinballs behält, weil Symbol 130 die größeren Ticks trägt. Das ist keine behaltene Quote. Die Einheit bleibt der Tick, solange `MESSUNGEN.md` die Zeile offen hat. Ein Wechsel der Einheit wird aus diesen beiden Tagen nicht gewählt.

Behalten gilt danach nur, wenn jedes Symbol unter seiner eigenen Basis liegt. Dieselbe Rechnung ist danach noch einmal auf denselben Stunden gelaufen. Die Zahlen stehen wieder so. Behalten ist an beiden Tagen falsch, weil Symbol 1 verliert. Symbol 130 behält an beiden Tagen auf beiden Höhen. Die dünne Zeile, der Aufschlag und das zweiseitige Intervall sind aus dem Bau entfernt.
