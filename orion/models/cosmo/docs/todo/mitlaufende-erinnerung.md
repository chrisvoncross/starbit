# Mitlaufende Erinnerung

Stand 2026-12-26. Der Zustand ist gebaut. `net/memory.py` trägt ihn. `STATE` und `MEMORY_STEPS` stehen in `config.py`.

## Warum diese Datei

Das Netz liest den Markt in Scheiben. Jede Scheibe ist ein rollendes Fenster bis jetzt. Die nächste Scheibe überlappt die vorige stark. In einem Blick steht jeder Druck einmal. Über die Blicke hinweg kommen dieselben Drucke wieder. Live geprüft: 20 Fenster ohne Doppelung, 19 von 19 Paaren überlappen.

Das Netz knüpft nicht an. Jeder Stempel ist ein neuer Blick. Was es eben gelesen hat, trägt es nicht weiter. Was links aus dem Fenster fällt, ist für den nächsten Blick weg.

Ein kompakter mitlaufender Zustand hält das große Bild. Das Modell merkt sich, was schon passiert ist, auch wenn der nächste Blick nur die letzten Drucke zeigt. Die Farm liegt schon gestreamt. Terabytes müssen nicht lokal als Ganzes liegen. Fehlen tut die Erinnerung des Netzes.

Für das Fenster ist der Reset der Flaw. Die Bestätigungslücke der letzten Wende bleibt ein eigener Fehler.

## Was 2026 trägt

Mamba-3, ICLR 2026, hält einen festen Zustand. Die Größe wächst nicht mit der Folge. Das ist dieselbe Familie wie LSTM: ein mitlaufendes Gedächtnis. Mamba-3 ist die 2026-Form, mit besserem Zustandsverfolgen. Der Zustand verdichtet. Genaues Wiederfinden einzelner alter Drucke bleibt die Stärke der Attention.

Deshalb bauen die starken 2026-Modelle hybrid: kurzes genaues Fenster plus verdichteter Zustand. Priming, Mai 2026: ein verdichteter Zustand neben der Attention ist nützlicher als ein größeres Fenster voller alter Drucke. Fast-Slow Latent Recurrence, 2026: der Zustand wird über die Beobachtungen nie zurückgesetzt. SAMBA und die Hybrid-Linien mischen gleitendes Fenster und festen Zustand.

Für Cosmo heißt das:

1. Das gleitende Fenster bleibt. Die letzten Sekunden liest der kausale Transformer genau.
2. Ein fester Zustand je Symbol läuft mit. Er wird im Lauf nie zurückgesetzt.
3. Der Zustand geht in jeden Blick. Nach dem Blick schreibt das Netz den neuen Zustand.
4. Training, Validierung, Beweis und Live tragen denselben Zustand.
5. Der Checkpoint hält den Zustand je Symbol. Resume setzt ihn. Eine neue Epoche startet leer.

Kein KV-Cache der alten Drucke. Das Alter wird bei jedem Blick neu geschrieben. Die Fenster überlappen. Ein Cache der alten Tokens wäre sofort alt.

Kein reines Mamba statt Transformer. Entry und Stop brauchen das genaue jetzige Fenster. Mamba allein verdichtet zu stark.

Kein längeres Fenster als Ersatz. Ein längeres Foto ohne Erinnerung bleibt ein Foto.

Keine Extra-Installation. `mamba-ssm` hat keine Räder für Torch 2.15. `xlstm` 2.0.6 lief auf diesem Torch schon nicht. Der Zustand bleibt Torch in `net/memory.py`. Mamba-3 ist die Idee.

## Schnitt

Die Sicht bleibt der jetzige Blick. Die Erinnerung gehört zum Netz.

| Sache | Eine Stelle |
|---|---|
| Zahlen | `config.py`: `STATE` ist die Breite des Zustands. `MEMORY_STEPS` ist die Zahl der inneren Schreibschritte. Start: `STATE = WIDTH`, `MEMORY_STEPS = 1`. Ungemessen. |
| Zustand halten, schreiben, lesen, sichern | neues `net/memory.py` |
| Zustand in den Blick legen | `net/net.py` |
| Jetziges Fenster | `sight/look.py` bleibt |
| Ein Zustand je Symbol im Lauf | Training, Beweis, Live |
| Zustand im Checkpoint | `run/ckpt.py` |

`sight/` bekommt kein zweites Gedächtnis. `look` schneidet weiter nur das Fenster.

## Ablauf eines Stempels

1. `look` baut das Fenster wie heute.
2. Das Netz liest Fenster plus den getragenen Zustand dieses Symbols.
3. Die Köpfe handeln aus diesem Blick.
4. `memory.py` schreibt den neuen Zustand aus dem Blick.
5. Der neue Zustand bleibt beim Symbol bis zum nächsten Stempel.
6. Im Training schreibt der vorige Stempel den Zustand mit Gradient. Sonst lernt das Schreiben nicht.

Ohne vorherigen Zustand startet der Lauf leer. Nach dem ersten Stempel ist der Zustand gefüllt.

## Prüfung vor dem nächsten Lauf

- Derselbe Stempel ohne Zustand und mit Zustand darf verschieden lesen.
- Der zweite Stempel sieht den Zustand des ersten.
- Ein neues Symbol startet leer.
- Checkpoint schreibt und setzt den Zustand.
- Training, Beweis und Live rufen dieselbe `memory.py`.
- Tests danach. Dann ein frischer Lauf. Kein Resume des toten Checkpoints.

## Was diese Datei nicht startet

Kein Beweis. Kein Live. Kein `base.pt`. Kein neuer Trainingslauf aus dieser Datei allein. Die Bestätigungslücke bleibt eigene Arbeit.

## Quellen

- Mamba-3, ICLR 2026: https://arxiv.org/abs/2603.15569
- Mamba-3, Tri Dao: https://tridao.me/blog/2026/mamba3-part1/
- Priming, Hybrid aus Transformer und festem Zustand, Mai 2026: https://arxiv.org/abs/2605.08301
- Fast-Slow Latent Recurrence, 2026: https://arxiv.org/abs/2604.01577
- DART, Attention über verdichtetem Zustand, August 2026: https://arxiv.org/abs/2608.02032
- FHCR, 2026: https://arxiv.org/abs/2602.19816
- State Stream Transformer V2, 2026: https://arxiv.org/abs/2605.00206
- Sliding-Window mit festem Zustand, Tensor Cache 2026: https://arxiv.org/abs/2605.22884
- Maglev, festes Gedächtnis 2026: https://arxiv.org/abs/2608.02870
- SAMBA, gleitendes Fenster plus Mamba: ICLR 2025
