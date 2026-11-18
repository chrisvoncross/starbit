# Messungen

Hier stehen nur Vergleiche, die der Bau nicht entscheidet. Eine Idee ohne zwei Arme und ohne eine vorher benannte Zahl steht hier nicht. `ARCHITECTURE.md` und `DESIGN.md` verweisen hierher. Sie wiederholen die Arme nicht.

Die Suche selbst steht hier nicht. Ob ein langes X einen Zustand trägt, entscheidet die eine Prüfung des Specs.

## Regel

Die Liste einer Zeile steht fest, bevor ihre erste Lenkstunde gelesen wird. Jeder Arm entsteht nur aus den Lernstunden, als Fit oder als Kontext. Die Lenkstunden wählen einen Arm nach der Zahl dieser Zeile. Die späteren Stunden lesen diesen Arm einmal. Ein Arm, der erst nach dieser Lesung dazukommt, ist eine neue Messung und trägt die alte Zahl nicht.

Eine Zeile, die die Einheit der Antwort ändert, endet, bevor Specs in der gewählten Einheit gegeneinander antreten. Ein Wechsel danach löscht die behaltenen Specs. Solange eine Zeile offen ist, gilt ihr Startarm.

Die Zahl ist je Zeile eine. Dieselbe Zahl auf beiden Armen. Eine zweite Zahl, die nur einem Arm hilft, wählt nicht.

## Offen

**Maßstab.** Gleichgewicht auf den letzten S Kerzen, Median und MAD, gegen einen abklingenden Maßstab mit Halbwertzeit. S und die Halbwertzeit stehen in der Liste, die vor der Lenkstunde festliegt. Zahl: Pinball der zwei Mediane, je Symbol gemittelt, dann ungewichtet über die Symbole. Startarm ist die Gleichgewichtung (`DESIGN.md`, Skala).

**Einheit.** Ticks gegen Basispunkte gegen die Spanne. Jeder Arm fittet und wertet in seiner Einheit. Zahl: derselbe Pinball. Startarm ist der Tick.

**Affine Streckung.** Mit gelernter affiner Skala je Kanal gegen ohne. Der Maßstab bleibt eine eigene Zahl im Kopf, die Rückrechnung bleibt. Zahl: derselbe Pinball. Startarm ist ohne.

**Weite.** CatBoost-Quantil gegen eine lineare Pinball-Schicht. Beide sehen dieselben eingefrorenen Merkmale, beide bekommen danach denselben MAPIE-Aufschlag. Zahl: Pinball des oberen Quantils auf den Lenkstunden. Die späteren Stunden lesen die Deckung einmal und wählen nicht neu. Startarm ist CatBoost.

**Quantil der Weite.** 0,8 gegen 0,9. Zahl: Abstand der Deckung auf den Lenkstunden zum genannten Quantil. Die späteren Stunden lesen die Deckung einmal und wählen nicht neu. Startarm ist 0,8. Die Zeile beginnt, wenn die Weite einen Kopf hat.

## Geschlossen

Keine.

## Nicht hier

**Prototypen.** sklearn Mini-Batch-k-Means ist das Werkzeug. Es verhindert eine eigene Schleife mit leeren Clustern. Ein Vergleich mit anderen Zuordnungen beginnt erst, wenn der Coder Vektoren hat. Die Zahl wäre dann der Pinball, nicht eine Note über die Cluster. Vorher ist jede Rangliste eine Zahl ohne Aufgabe.
