# Architecture

Die Aufgabe steht fest. Am Schluss einer Kerze schätzt Nova die zwei Abstände der nächsten Kerze (`zielbild.md`). Die erste Rechnung ist fest: jede Spalte dieser einen Kerze, der Pinball bei 0,5, mehr als eine Lernstunde. 0,8 ist der offene Start einer zweiten Höhe. Welche Spalten, welches Fenster und welche Lage eine spätere Rechnung prüft, schreibt das System erst, wenn diese Zeile auf den späteren Stunden unter der blinden Schätzung liegt. Das ist Self-Ask innerhalb der Aufgabe ([Self-Ask](https://arxiv.org/abs/2210.03350); [Asking the Right Questions](https://arxiv.org/abs/2602.19069)). Der Rahmen bleibt außen: die zwei Abstände, der Zeitschnitt, die Prüfung ([Letting AI Formulate the Research Question](https://arxiv.org/abs/2610.39620)).

Eine Vermutung ist ein Spec und die Gewichte, die ein Fitter darauf setzt. Der Spec nennt Spalten, Fenster, Block, Verlust und, wenn die Lage mitreden soll, das Tor. Er nennt keine Schwelle und kein Gewicht. Der Fitter der ersten Rechnung ist CatBoost. Er bewegt die Bäume nur auf den Lernstunden. PyTorch trägt den Pinball der Uhr in `fit/head.py` und ist diese Rechnung nicht. Behalten gilt nur, wenn jedes Symbol unter seiner eigenen Basis liegt. Das Sprachmodell stimmt nicht mit.

Dieselbe Teilung ist gemessen. Autor der Gleichung, Entscheider über Kandidaten, Controller der Suche, volles Sprachmodell, reine Numerik. Der Controller lag vorn: er grenzt den Suchraum ein, die Numerik fittet, eine feste Metrik behält. Der Autor blieb an vertrauten Formen hängen. Der Entscheider verfehlte Kandidaten mit dichtem Restfehler ([Language models guide symbolic equation discovery](https://arxiv.org/abs/2607.04156)). Der Block hier ist ein Netz oder ein Booster. Die Teilung der Rollen bleibt.

JAX rechnet denselben Gradienten. Es ist kein anderer Sucher. Die Prognose bleibt die nächste Kerze. Der Blick zurück auf die letzten X Kerzen ist ein anderes Stück. X kann lang sein, ohne dass die Prognose über viele Kerzen läuft. Eine kurze Zeile trägt X nur, solange X als Spalten noch lesbar ist. Wird der Blick ein Zustand, der unterwegs vergisst, ist dieser Zustand ein Kandidat, nicht der Kopf. Auf Vorhersage-Benchmarks in der Größe eines solchen Fits lag xLSTM vor Mamba-2, von einer bis vierzig Millionen Parametern ([On Subquadratic Architectures](https://arxiv.org/abs/2606.12364)). Auf Finanzaufgaben liegt ein bloßes Mamba hinter einer einfachen Baseline, Sharpe 0,36 gegen 0,77 für ein AR(1) je Feature auf täglichen Futures ([How do standard time series forecasting benchmarks translate to finance?](https://arxiv.org/abs/2603.01820)). Wo Mamba gewinnt, ist der Kontext lang und das Ziel ein anderes ([HAN-Mamba](https://arxiv.org/abs/2610.10323)). Der Kopf bleibt der Pinball der kurzen Zeile, auf den zwei Abständen in Ticks des Symbols. Ein Sequenzzustand bleibt nur, wenn der ganze Stand damit die späteren Stunden schlägt. Seine Zelle kommt aus NX-AI/xlstm. Titans schreibt denselben Zustand zur Laufzeit um. Das widerspricht dem eingefrorenen Stand.

Ein World Model setzt die Eingabe fort ([Ha und Schmidhuber](https://arxiv.org/abs/1803.10122)). Der nächste Zustand einer Kerze ist fast Rauschen. Der Verlust fällt, solange Skala und übliche Spanne fehlen, und steht dann. Es stellt keine zweite Frage. Für diese Aufgabe ist es das falsche Werkzeug. Ein Decision Transformer lernt Handlungen aus einer gewünschten Rendite ([Decision Transformer](https://arxiv.org/abs/2106.01345)). Er legt Abstand und Quote in einen Test. Nova bleibt die bedingte Quantilregression der zwei Abstände. Der Coder trägt die Lage erst, wenn diese Zeile je Symbol behält. Die erste Rechnung hat keinen Coder.

Behalten ist die Prüfung auf Stunden, die der Fitter nicht bewegt hat ([DiscoPER](https://arxiv.org/abs/2607.01131)). Überraschung für das Sprachmodell behält nichts ([AutoDiscovery](https://arxiv.org/abs/2507.00310)). Von AutoDiscovery bleibt die Schleife aus Vorschlag, Rechnung und Speicher. Die Belohnung bleibt draußen: eine Verschiebung der eigenen Überzeugung ist kein bestandener späterer Stunde.

Die Lernstunden fitten. Die Lenkstunden wählen den nächsten Spec. Die späteren Stunden lesen einen Spec einmal. DiscoPER wertet die gehaltene Menge einmal, damit die Suche die Prüfung nicht nachstellt. Ein Spec, der nach dieser Lesung geändert wird, ist ein neuer Spec und trägt die alte Zahl nicht.

Bestandene und verworfene Specs liegen in getrennten Speichern, mit den eingefrorenen Gewichten, dem Fehler und den Schnitten. Die nächste Runde liest beides, nicht die Namen. Daraus kommt eine Lücke, ein Schnitt, der den Vorsprung trägt, oder ein Spec aus mehreren bestandenen ([DiscoPER](https://arxiv.org/abs/2607.01131)). Am Anfang sind die Speicher leer. Der Spec ist dann frei. Auch später darf ein freier Spec neben dem abgeleiteten stehen ([AutoDiscovery](https://arxiv.org/abs/2507.00310)).

Scheitert der Fit oder die Ausführung, bleibt der Spec. Der Fit wird korrigiert und wiederholt. Erst ein sauberer Lauf behält oder verwirft ([AutoDiscovery](https://arxiv.org/abs/2507.00310)).

Zwei Specs, die auf den Lernstunden dieselben Abstände liefern, sind einer ([AutoDiscovery](https://arxiv.org/abs/2507.00310)).

Ein Zwischenspec muss die späteren Stunden nicht allein bestehen. Er bleibt, wenn ein späterer Spec ihn benutzt und dieser besteht ([Self-Ask](https://arxiv.org/abs/2210.03350)).

Die Lage beginnt erst nach einem Behalten je Symbol. Vorher liegt kein Coder im Baum. Sie ist ein Vektor des bisherigen Fensters, nicht die Identität der Kerzen und nicht ein Satz. Der Coder zieht das Preisniveau ab und zieht Fenster gleicher Form zusammen. Ähnliche Lagen liegen nahe, auch wenn kein Preis übereinstimmt. Der Kopf liest diesen Vektor über ein Tor und gibt die zwei Abstände. Beides sind Gewichte desselben Stands. Am Schluss ist das ein Durchlauf. Getrennt wird nur gebaut und gewertet, damit ein Teil, dessen Wegfall den Pinball nicht verschlechtert, draußen bleibt. Gefittet wird auf den Lernstunden, danach eingefroren. Am nächsten Schluss wird der Vektor neu gerechnet. Eine nahe Lage öffnet dasselbe Tor. Eine Lage fern von allem Gelernten fällt auf den Mittelpunkt zurück ([MERA](https://doi.org/10.1145/3701716.3715513); [Regime-Aware Portfolio Management](https://arxiv.org/abs/2608.28252)).

Die Rückmeldung ist der Vektor der Nachbarschaft und ihr Fehler auf den Lenkstunden. Der Kopf folgt dem Pinball. Der Coder legt die Nachbarschaften. Der Pinball darf den Vektor lesen und formt den Coder nicht allein, sonst bleibt nur, was die zwei Abstände sofort brauchen. Danach steht der Coder. Auf den Lernstunden entstehen Prototypen dieser Vektoren. Ein Projektor, eine Schicht, legt den Vektor in den Eingaberaum des Schreibers und fittet dort nur die Kennung des Prototyps. Der Coder bleibt in diesem Schritt stehen. Der Fehler wird dabei nicht gelernt. Er liegt als Zahl daneben. Ein Satz und eine vorher benannte Form sind kein Ziel ([TS-Reasoner](https://arxiv.org/abs/2510.03519)). Der Vektor ist nicht die Prognose. Nimmt der Schreiber keinen Vektor an, ist die Meldung diese Kennung und diese Zahl. Ein zweiter Stand für die Lage existiert nicht.

Im Live läuft der eingefrorene Stand. Eine geschlossene Kerze rückt in ein späteres Lernfenster. Sie bewegt die Gewichte nicht, die die offene Kerze quotieren, und sie bewegt auch nicht allein die nächste. Ein neuer Stand ersetzt den alten nur nach bestandener Prüfung. Ein Update pro Kerze jagt das Rauschen der einen Beobachtung ([Updating the Model on Every Bar](https://blog.mathquant.com/2026/08/26/updating-the-model-on-every-bar-is-it-adapting-to-the-market-or-chasing-noise-an-fmz-rust-online-learning-comparison.html)).

Die Maker-Quote ist eine zweite Stufe mit eigener Prüfung. Nova legt sie nicht (`zielbild.md`). Sie beginnt, wenn jedes Symbol beim Pinball des Medians unter seiner eigenen Basis liegt. CatBoost trägt diesen Median. 0,8 ist der offene Start einer zweiten, einseitigen Höhe, kein zweites Optimum. Ein zweiseitiges Intervall hat den Intervall-Score und ist diese Prüfung nicht. Ein Fill hängt an Queue, Latenz und Adverse Selection. Beides in einem Test vermischt Lage und Quotierung.

## Gebraucht

Gebraucht heißt: jede Teilmenge, die auf den späteren Stunden besteht, enthält das Stück ([Feature Necessity and Relevancy](https://arxiv.org/abs/2210.15675)). Alle Teilmengen zu fitten wächst zu schnell. Der Bau streicht zuerst ein Stück. Paare nur dort, wo zwei Stücke allein entbehrlich wirken und zusammen nicht ([Disentangling Interactions](https://arxiv.org/abs/2410.23772)). Die Zahl der Refits ist gedeckelt. Was darüber liegt, bleibt unbestimmt.

Ob das Stück nur zum Finden nötig war, sieht diese Prüfung nicht. Dafür wird es aus dem Speicher genommen und die Suche K mal neu laufen gelassen. K setzt der Start. Kommt ein bestandener Spec, war es zum Finden nicht nötig. Kommt keiner, gilt das für diese K Läufe. Ein Abschluss über alle denkbaren Ersatzwege steht nicht fest.

## Offene Fragen

Ein Abschluss über alle denkbaren Ersatzwege steht nicht fest.

Welche Stücke ein Spec hat, setzt der Bau. Die Teilmengenprüfung setzt voraus, dass ein Stück entfernbar und der Rest neu fittbar ist.

Die Vergleiche, die der Bau nicht entscheidet, stehen in `docs/MESSUNGEN.md`.

## Quellen

- [Self-Ask](https://arxiv.org/abs/2210.03350), Press et al., 2023.
- [Asking the Right Questions](https://arxiv.org/abs/2602.19069), 2026.
- [Language models guide symbolic equation discovery by controlling search](https://arxiv.org/abs/2607.04156), 2026.
- [Letting AI Formulate the Research Question](https://arxiv.org/abs/2610.39620), 2026.
- [AutoDiscovery](https://arxiv.org/abs/2507.00310), 2025. [Beschreibung](https://allenai.org/blog/autodiscovery).
- [DiscoPER](https://arxiv.org/abs/2607.01131), 2026.
- [World Models](https://arxiv.org/abs/1803.10122), Ha und Schmidhuber, 2018.
- [Decision Transformer](https://arxiv.org/abs/2106.01345), Chen et al., 2021.
- [Conformalized Quantile Regression](https://arxiv.org/abs/1905.03222), Romano, Patterson und Candès, 2019.
- [On Subquadratic Architectures](https://arxiv.org/abs/2606.12364), 2026.
- [How do standard time series forecasting benchmarks translate to finance?](https://arxiv.org/abs/2603.01820), 2026.
- [HAN-Mamba](https://arxiv.org/abs/2610.10323), 2026.
- [A Controlled Comparison of Deep Learning Architectures for Multi-Horizon Financial Forecasting](https://arxiv.org/abs/2603.16886), 2026.
- [Strictly Chronological CNN Embeddings with Gradient-Boosted Trees](https://doi.org/10.3390/sym18030416), 2026.
- [Regime-Aware Mixture of Experts](https://dl.acm.org/doi/10.1145/3844275.3844281), 2026.
- [MERA](https://doi.org/10.1145/3701716.3715513), 2025.
- [Regime-Aware Portfolio Management via Retrieval-Augmented LLM-Guided Expert Switching](https://arxiv.org/abs/2608.28252), 2026.
- [GTH-Net](https://www.mdpi.com/2076-3417/16/7/3294), 2026.
- [TS-Reasoner](https://arxiv.org/abs/2510.03519), 2025.
- [Updating the Model on Every Bar](https://blog.mathquant.com/2026/08/26/updating-the-model-on-every-bar-is-it-adapting-to-the-market-or-chasing-noise-an-fmz-rust-online-learning-comparison.html), 2026.
- [Feature Necessity and Relevancy](https://arxiv.org/abs/2210.15675), 2022.
- [Disentangling Interactions and Dependencies in Feature Attribution](https://arxiv.org/abs/2410.23772), 2024.
