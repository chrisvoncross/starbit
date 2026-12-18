# Lehre nach dem Abschnitt

Gewählt: Counterfactual Distillation. Die Korrektur aus dem Fehlversuch geht in die Gewichte. Der nächste Abschnitt sieht die geschriebene Lehre nicht. Er sieht den Weg bis zum Stempel, und die Korrektur muss aus diesem Weg kommen.

Der Blick nennt kein Extrem. Jeder Druck bis zum Stempel liegt da, skaliert an der eigenen bisherigen Schwankung, nichts danach. Minimum, Maximum und letzter Druck sind keine Eingabe und kein Zusatz in der Entscheidung. Wohin der Blick geht, lernen die Gewichte. Die Destillation schreibt die Korrektur dorthin, damit der nächste Abschnitt den Weg liest und von selbst dort hinsieht. Der Lauf, der das tut, steht noch nicht im Lerner.

Der Entwurf aus derselben Arbeit, noch nicht gebaut. Nach einem Fehlversuch oder alle K Schritte nennt die Policy einen früheren Schritt τ und eine Erfahrung e. Der Stand bei τ wird zurückgesetzt, die Aktion a′ entsteht nur mit e im Kontext. Die Übung wirft e weg und zieht die Policy auf a′ aus dem Weg allein:

L_cf = −E[log π(a′ | Weg bis τ)]

Gelungene Läufe werden daneben geprobt, damit die Korrektur das schon Getroffene nicht löscht:

L_reh = −E[log π(a | Weg)]

In der Arbeit liegt das zwischen den Gruppenschritten: alle 50 GRPO-Schritte fünf solche Zyklen. Auf Sokoban hebt das Pass@1 von 70.70 % auf 78.70 %, acht Punkte über verlängertes GRPO. Das ist deren Aufgabe, nicht dieses Band. Der nächste Abschnitt hier sieht e nicht.

Reflexion hält das nicht. Sie schreibt die Lehre als Text in den nächsten Versuch. Der nächste Abschnitt trägt damit den Spickzettel, nicht die Fähigkeit. Für diesen Schnitt reicht das nicht: die Linie soll aus dem Zusammentreffen auf dem Weg kommen, und die Zukunft des neuen Abschnitts bleibt draußen.

Quellen der Wahl:

- Wang et al., Counterfactual Distillation: Internalizing Reflective Experience into LLM Agent. März 2026. https://arxiv.org/html/2603.16843
- Die Gruppe allein schärft den schon gelungenen Satz und lässt den Weg liegen. Dieselbe Arbeit, gegen GRPO gehalten.

Reflexion, zum Vergleich, nicht gewählt:

- Shinn et al., Reflexion: Language Agents with Verbal Reinforcement Learning. NeurIPS 2023. https://arxiv.org/abs/2303.11366
- Dieselbe Form, 2026 nur nacherzählt: https://policy-gradient-lab.github.io/posts/2026/llm-reasoning-series-reflexion/

Daneben, nicht gewählt: PivoARL setzt nach dem Fehlversuch nur ab der falschen Stelle neu an. Juli 2026. https://arxiv.org/abs/2607.03702

Der Schnitt bleibt. Die Wahl nur auf dem vergangenen Stück, gezählt auf dem nächsten. Rückspiegel 0.56 gegen 0.34, wenn die Wahl nur die Vergangenheit kennt. https://mynameisjanus.github.io/part-04-strategy-development/08-validation-and-overfitting/ Walk-forward, jeder Test liegt nach seiner Übung: https://danielsiegle.com/quant-lessons/backtest/walk-forward/
