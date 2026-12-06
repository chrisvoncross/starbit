# Methode

Stand 2026-12-06. Das ist der Vertrag der Läufe unter `polaris/docs/runs/mark/`. Die Zahlen eines Laufs stehen in seinem `read.txt`. Die Zeile im `LEDGER.md` zeigt nur Auftrag, Fenster und Ergebnis. Die Decke der Beine, ohne Regel, steht in `OPTIMUM.md`.

## Was ein Lauf ist

Ein Auftrag unter `polaris/docs/orders/` ist vor dem Lauf geschrieben. Er nennt das Fenster, die Schwelle und ob gesucht wird oder eine schon benannte Regel nur noch gezählt wird. Die Suche wählt auf dem frühen Teil. Die Lesung ist einmal, auf dem späteren Teil, und ändert die Familie nicht. Eine festgeschriebene Regel hat keine Suche: Schwelle und Seite stehen im Auftrag, das Fenster wird nur gezählt.

Ein Fenster, das in einer Lesung stand, wird nicht noch einmal zur Wahl benutzt. Die verbrauchten Fenster stehen im Ledger.

## Die Marke

Ein Print zählt nur in der nahen Hälfte des Wegs zur nächsten Umkehr und mindestens 200 ms vor ihr. Die Umkehr ist die, deren Gegenlauf mindestens 200 ms hält. Basis ist der Anteil solcher Prints ohne Regel. Die Trefferquote ist Treffer durch Feuer, daneben die Basis, die Feuerquote und die Zahl der getroffenen Wenden. Unter der im Auftrag genannten Wendenzahl ist die Quote keine Lesung.

## Was die Familie darf

Abweichung ist der letzte Wert gegen Median und MAD der früheren Werte auf demselben Bein. Gegensignal ist das Auseinanderlaufen der letzten Vorzeichen. Ein Schnitt auf der Abweichung ist ein Rand, nicht die Aussage, dass der Wert existiert. Die Schwelle eines Rands kommt aus dem Merkmal des frühen Teils, nicht aus der Marke.

Der Code davor hat andere Fragen gezählt. 1-s-Takt, weiche Marke „lead mindestens 200“ auf fast jeder Zeile, Pearson über das ganze Fenster. Die stehen im Ledger. Sie sind nicht dieser Vertrag.

## Was aus einem Lauf nicht folgt

Die Lesung schreibt die nächste Familie nicht. Eine hohe Quote auf wenigen Wenden wird nicht zur nächsten Spalte. Die nächste Familie ist ein neuer Auftrag, vor dem nächsten Band. Polaris zählt. Er wählt nicht den nächsten Versuch aus der letzten Zahl.
