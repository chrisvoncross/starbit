# asof — Bauart

Festgehalten am 2026-11-27. `asof` schließt ein Fenster, ordnet es und legt es ab. Das Ergebnis ist ein Log. Eine Zeile des Logs ist eine Zeile der Börse, kein Stand zu einem Zeitpunkt. Der Ordner liegt neben `ingress/` und `models/`.

Der Name stammt vom alten Plan, einem Join auf einen Zeitpunkt. Diesen Join gibt es hier nicht mehr. Der Ordner behält den Namen.

Gebaut ist nichts. Dieser Text ist der Bauplan.

## Urteil

Die Frage war, ob es diesen Ordner braucht oder nur eine Funktion in Cosmo. Nötig ist eine Operation: ein geschlossenes Fenster je Strom nach `symbol_id` und `recv_ms` ordnen. Was der alte Plan hier sonst baute, ist gestrichen: die Zeile zu einem Zeitpunkt, die Abstände, das Buch, der letzte Stand.

Die Operation braucht einen eigenen Ort. Drei Dinge darf weder Helios noch `path` in Cosmo tun.

- **Helios rufen.** Cosmo ruft Helios nicht und öffnet den Bucket nicht. Riefe `path` eine Sortierfunktion, die Helios ruft, läse der Trainer den Bucket über eine Ecke und hielte die Zugangsdaten. Die Grenze hält nur, wenn die Übergabe eine Datei ist.
- **Das Fenster schließen.** Zehn Tabellen haben zehn Hints und keinen gemeinsamen Commit. Helios gleicht sie nicht an. Ob jeder Strom das Fenster deckt, ist ein Urteil über mehrere Tabellen. Cosmo sieht den Plan nicht.
- **Ordnen.** Helios sortiert nicht, es gibt die Reihenfolge des Plans aus. `path` kennt `t`. Die Ordnung darf `t` nicht kennen. Sie gilt für jedes `t`, das später im Fenster gewählt wird.

Das begründet den Ordner. Dass die geordneten Zeilen auch als Datei liegen bleiben, begründet zweierlei.

- **Die Lebensdauer im Bucket.** Der Pin gibt zwei Lesern dieselben Zeilen, solange die geplanten Dateien liegen. Danach nicht (`orion/ingress/helios/ARCHITECTURE.md`). Ein Snapshot lebt ein bis zwei Siegel. Der See wurde mindestens einmal geleert. `tree` läuft nach `fit`, `exam` nach beiden. Ist der See dazwischen leer, sieht der Baum ein anderes Band als das Netz oder keines, und ein Urteil der Prüfung lässt sich nicht nachlesen.
- **Die Wiederholung.** Dasselbe Fenster lesen mehrere. `fit` liest die Lernstunden. Jeder Kandidat für `N`, `R` und `M` liest die Lenkstunden. `tree` liest dieselben Nachrichten wie `fit`. Ohne Datei holt und sortiert jeder davon neu. Fast alles ist `depth`: unter `event_day=2026-11-26` lagen bei der Zählung 17 Depth-Dateien mit rund 9,2 GB und 17 Deal-Dateien mit rund 0,06 GB.

Die Kopie ist die einzige lokale. Helios legt keine Datendatei ab. Sie umfasst sieben Ströme, ein Fenster und die Spalten der Börse.

Nicht belegt ist, dass die Sortierung teuer ist. Zeit und Speicher sind nicht gemessen. Der zweite Grund trägt deshalb nur den Abruf, nicht die Sortierung. Hielte der Farmer die Dateien, gäbe der Pin allein jedem Leser dieselben Zeilen. Dann stünde die Datei nur noch auf der Grenze und auf einer ungemessenen Ersparnis. Wer sie dann streicht, gibt die Grenze auf: der Trainer liest über `asof` den Bucket, und jeder Leser sortiert selbst. Heute hält der Farmer die Dateien nicht. Die Datei bleibt.

## Korn

Das Korn ist die Zeile der Börse: eine Ebene einer Depth-Version, ein Deal, ein Ticker, ein Fair, ein Index, ein Funding, ein Contract. So liegt das Band.

Die Punkt-in-Zeit-Zeile ist das Werkzeug für eine Feature-Tabelle: zu jedem genannten Zeitpunkt der jüngste Wert, der nicht später ist (Databricks, Point-in-time feature joins, Stand 2026-09-11; Feast, Point-in-time joins). Diese Zeile ist ein Stand. Der Weg zwischen zwei Ständen fehlt. Cosmo liest den Weg. Für dieses Band ist sie das falsche Produkt.

Von dort bleibt eine Regel: Verfügbarkeit ist eine eigene Uhr. Feast filtert auf Wunsch `created_timestamp <= Zeitpunkt`, damit ein nachgetragener Wert nicht ins Training leckt (`filter_by_created_timestamp`). Databento führt den Empfangsstempel `ts_recv` neben dem Stempel der Börse und sagt nur für `ts_recv` Monotonie je Symbol zu. Den Stempel der Börse reicht es unverändert durch, auch wenn er zurückläuft (Databento, Timestamps). Hier ist die Uhr `recv_ms`. `ts` und `cts` bleiben Spalten. Sie ordnen das Log nicht.

Monoton ist `recv_ms` im See nicht. Gemessen in einer Datei: je Symbol läuft `recv_ms` bei `depth` bis 188 ms zurück, bei `deal` bis 30 s. Deshalb wird sortiert.

Ein Raster entsteht nicht. ReIMTS behält die ursprünglichen Stempel und verwirft ein Resampling, das daraus eine grobe Skala macht (ICLR 2026). Der langsame Zweig von Cosmo tastet dieselben Stempel ab.

## Ströme

Für Cosmo sind es sieben: `depth`, `deal`, `ticker`, `fair_price`, `index_price`, `funding`, `contract`. Der Aufrufer nennt sie. Einen Default, der andere dazu nimmt, gibt es nicht.

Drei Tabellen kommen nicht ins Log. Der Grund steht nur hier.

- `kline` ist eine Kerze. Sie fasst Deals in ein Raster.
- `depth_step` ist dieselbe Tiefe in gröberen Preisstufen.
- `depth_top` ist ein Bild der obersten 20 Ebenen je Seite, keine Nachricht über eine Änderung. Gemessen an BTC, `symbol_id` 188, erste Row Group der frühesten Datei vom 2026-11-26: `depth` steigt je Version um eins, 138848 von 138848. `depth_top` kommt im Median alle 528 ms mit 40 Zeilen. Bei gleicher Version und gleichem Preis ist die Menge in 485 von 539 Fällen ungleich. Zwanzig Bilder, dazwischen `depth` fortgeschrieben: 13 treffen das nächste Bild nicht. Bild und Strom widersprechen sich an derselben Ebene. Im Log stünden zwei Quellen für dieselbe Menge, und der Takt des Bildes wäre ein Raster. Die Regel, das Bild sei der Anker für `depth`, ist falsch. Ein `book.py` entsteht nicht.

## Fenster

Das Fenster `[a, b)` ist eine Lesegrenze auf `recv_ms`. Es ist kein Bin. Keine Zeile wird einer Stelle im Fenster zugeordnet. Eine Millisekunde ohne Nachricht bleibt leer. Sie wird nicht gefüllt.

Zu ist ein Fenster, wenn jeder Strom es deckt. Das prüft Schritt 2.

`asof` kennt kein `t`. Das Log enthält deshalb zu jedem `t`, das Cosmo darin wählt, auch die Nachrichten danach. Das Label braucht sie. Dass sie nicht in die Token geraten, ist Sache von Cosmo und steht dort.

Die Rollen der Stunden kennt `asof` auch nicht. Lern-, Lenk- und spätere Stunden schneidet Cosmo auf `recv_ms` im Log. Zwei Logs mit aneinander grenzenden Fenstern liest `path` je Symbol hintereinander. Die Ordnung bleibt, weil `a` und `b` auf dem Schlüssel der Sortierung schneiden.

## Ordnung

Die Ordnung ist total. Sie steht nur hier.

1. `symbol_id`.
2. `recv_ms`.
3. Rang des Stroms: `depth`, `deal`, `ticker`, `fair_price`, `index_price`, `funding`, `contract`.
4. Stelle der Zeile im Plan: Datei, Row Group, Zeile.

Schlüssel 1, 2 und 4 liegen in der Datei jedes Stroms. Schlüssel 3 liegt in `manifest.json`. Er greift erst, wenn `path` die Ströme eines Symbols zu einer Folge legt. `asof` legt sie nicht zusammen. Die Ströme haben verschiedene Spalten. Eine gemeinsame Tabelle wäre wieder eine gebaute Zeile.

Der Rang ist eine Setzung. `recv_ms` löst bis zur Millisekunde auf. Welche von zwei Nachrichten derselben Millisekunde zuerst kam, weiß das Band nicht. Jede feste Folge täte es. Diese steht fest, damit zwei Läufe dieselbe Folge bauen. Der Rang ist keine Spalte und kein Merkmal. Was er sagt, sagt der Name des Stroms schon.

Auch Schlüssel 4 ist eine Setzung. Ob die Reihenfolge in der Datei die der Ankunft ist, ist nicht belegt. Fest ist sie: derselbe Plan gibt dieselbe Folge.

`symbol_id` steht vorn, weil Cosmo je Symbol eine Folge liest. Die Fußzeile trägt je Row Group die Unter- und Obergrenze von `symbol_id`. `path` öffnet nur die Row Groups seines Symbols. Den Seitenindex nutzt PyArrow beim Lesen nicht (PyArrow 26.0.1, `ParquetWriter`).

## Aufruf

```python
build(window, out, streams, slack_ms)
```

| Parameter | Bedeutung |
|---|---|
| `window` | `[a, b)` auf `recv_ms`. |
| `out` | Ordner des Logs. Trägt er schon ein Manifest, bricht der Lauf ab. Ein Log wird nicht überschrieben. |
| `streams` | Die Ströme, genannt vom Aufrufer. |
| `slack_ms` | So weit muss ein Strom über `b` hinaus reichen, damit das Fenster als zu gilt. Kein Default. Der Wert steht im Manifest. |

Wer `build` ruft, ist kein Modul von Cosmo. Cosmo bekommt den Ordner.

## Schritte

**1. Pin.** `source.py` ruft `orion.ingress.helios.pin` für die genannten Ströme und das Fenster. `plan.json` liegt im Ordner des Logs.

**2. Schließen.** Der Plan nennt je Strom die Reichweite von `recv_ms`. Ein Strom deckt das Fenster, wenn seine Reichweite bei oder vor `a` beginnt und bei oder nach `b + slack_ms` endet. Deckt einer der Ströme `depth`, `deal`, `ticker`, `fair_price`, `index_price` oder `funding` nicht, bricht der Lauf ab. Diese sechs laufen dauernd. Das Fenster kürzt der Aufrufer, nicht `asof`. Beginnt ein Strom erst nach `a`, war der See dort leer oder der Strom still. `asof` rät nicht, welches von beiden.

`depth` und `deal` ohne eine geplante Datei im Fenster brechen ab. Die Reichweite ist nur Minimum und Maximum über die Dateien des Snapshots. Ein Loch dazwischen hat dieselben Grenzen wie eine stille Minute, und diese beiden Ströme sind auf dem gemessenen Band nicht still. Die anderen vier dürfen ohne Zeile im Fenster bleiben. Das Manifest nennt dann null Dateien.

`contract` ist dünn. Sein letzter Stempel sagt nicht, ob der Strom bis `b` reicht. Für `contract` prüft `asof` die Reichweite nicht und schreibt das ins Manifest.

`slack_ms` ist eine Setzung. Gemessen ist der Rücklauf von `recv_ms` in einer Datei. Ob eine später gesiegelte Datei Zeilen mit `recv_ms` vor `b` trägt, ist nicht gemessen.

**3. Scan.** `source.py` ruft `orion.ingress.helios.scan` je Strom. Arrow-Batches, Reihenfolge des Plans, alle Spalten, Werte unverändert, `decimal(38,12)` bleibt decimal.

**4. Ordnen.** `order.py` ist die eine Empfangsfolge: stabil nach `symbol_id`, dann `recv_ms`. Zeilen mit gleichem Schlüssel behalten die Reihenfolge des Plans. Eine Grenze gibt eine Zeile frei, sobald der Scan sie um mehr als die Grenze hinter sich hat. Ohne Grenze verlassen dieselben Zeilen am Ende. `ts`, `cts` und die Version sind kein Schlüssel. Keine Zeile fällt weg. Keine wird gefaltet.

Eine gesetzte Grenze gibt Zeilen frei, bevor der Scan zu Ende ist. Ohne Grenze hält `order` den Strom bis zum Ende. Acero sortiert nicht.

**5. Schreiben.** `build.py` schreibt je Strom eine Parquet-Datei. Die Spalten sind die der Börse. Keine kommt dazu, keine fällt weg. Die Fußzeile nennt die Sortierung (`sorting_columns`). Der Schreiber prüft diese Angabe nicht (PyArrow, `ParquetWriter`). Die Zusage kommt aus `order.py` und `test_order.py`. Die Zeilenzahl je Strom muss der Zahl gleichen, die der Scan im Fenster ausgegeben hat. Sonst bricht der Lauf ab.

`manifest.json` trägt das Fenster, `slack_ms`, die Ströme, die Rangfolge, den Hash des Plans, einen Hash über die Dateiliste (Pfad, Größe und Zeilenzahl jeder geplanten Datei) und je Strom Zeilenzahl, Reichweite und ob die Reichweite geprüft wurde. Geschrieben wird unter einem vorläufigen Namen, am Ende umbenannt.

Dieselbe Anfrage, dasselbe Fenster, dieselben Ströme, dasselbe `slack_ms`, gibt dieses Manifest zurück. Es wird nicht gescannt und nicht sortiert. Ein anderes Fenster oder eine andere Stromliste in dem Ordner bricht ab. Das Log wird nicht überschrieben.

## Das Log danach

**Wiederholen.** Aus `plan.json` bauen `scan` und `order.py` dasselbe Log neu, Zeile für Zeile in derselben Folge, ohne Iceberg. Das gilt, solange die geplanten Dateien im Bucket liegen. Danach ist das Log die einzige Kopie und nicht mehr prüfbar. Der Hash des Plans enthält die `snapshot_id` und ändert sich mit jedem Siegel. Zwei Logs desselben Fensters sind gleich, wenn der Hash über die Dateiliste gleich ist.

**Lesen.** `read` öffnet aneinander grenzende Logs und sortiert nicht. Das nächste Fenster beginnt am Ende des vorigen. Eine `recv_ms` steht in einem Fenster. Je Strom werden die Symbole über die Fenster aneinandergereiht. Das ist dieselbe Folge wie eine Sortierung der Vereinigung. `path` öffnet ein Log oder einen Ordner solcher Logs für ein Symbol und ruft weder Helios noch `asof`. Token, Touch, Skala und Label baut Cosmo selbst.

## Module

| Pfad | Tut | Tut nicht |
|---|---|---|
| `source.py` | Schritte 1 bis 3. Einziger Import von Helios. Prüft die Reichweite. | Öffnet `warehouse/` nicht. Kein PyIceberg, kein S3. Kürzt das Fenster nicht. Ändert keine Werte. |
| `order.py` | Schritt 4. Sortiert einen Strom stabil nach `symbol_id` und `recv_ms`. | Ordnet nicht nach `ts`, `cts` oder Version. Wirft keine Zeile weg. Legt keine Ströme zusammen. Kennt kein `t`. |
| `build.py` | Schritt 5, `build` und `read`. Schreibt das Log und das Manifest. Dieselbe Anfrage sortiert nicht. Aneinander grenzende Logs werden in Fensterordnung gelesen. | Baut kein Buch, keinen Touch, keinen letzten Stand. Skaliert nicht. Setzt kein Label. Schreibt nicht in den Bucket. Überschreibt kein Log. |
| `tests/` | `test_order.py`, `test_build.py`, `test_fence.py`. Nur gebaute Daten. `test_fence.py` verbietet `pyiceberg`, S3, `orion.ingress.nebula`, `orion.models`, `book` und `label`. | Öffnet den Bucket nicht. |

Es sind drei Module, weil es drei Gründe zur Änderung gibt: der Vertrag mit Helios, die Ordnung, die Datei. Weitere gibt es nicht. Kein `book.py`, kein `last.py`, kein `label.py`, kein `scale.py`, kein `rows.py`.

## Farmer

Die Liste steht in `orion/ingress/helios/ARCHITECTURE.md` unter „Was beim Farmer liegt“. `asof` heilt keinen der sieben Punkte. Zwei treffen es selbst.

- Es gibt keinen Commit über mehrere Tabellen. Deshalb Schritt 2. Ein zu kurzer Strom bricht ab.
- Der See wurde mindestens einmal geleert. Das Log überlebt das. Prüfbar gegen den Bucket ist es danach nicht mehr.

Einen REST-Schnappschuss des Buchs verlangt `asof` nicht. Dieses Log führt kein Buch.

## Offen

Nichts davon ist gemessen.

- Der Rücklauf von `recv_ms` über eine Siegelgrenze. Davon hängt ab, ob `slack_ms` das Fenster wirklich schließt.
- `contract`: das Schema, insbesondere die Spalte der Tickgröße, und der Takt. Ist der Takt lang, liegt die letzte Nachricht vor `t` vor `a`, und Cosmo fehlt die Einheit. Ob `contract` dann eine eigene Untergrenze braucht, entscheidet diese Messung.
- Zeit und Speicher der Sortierung eines Depth-Fensters. Gerechnet wie bei Helios, 1 GB je 17 Mio. Zeilen, hält eine Depth-Datei von 67 Mio. Zeilen rund 4 GB, bevor sortiert ist.
- Die Größe des Logs gegenüber den geplanten Dateien.
- Helios und `asof` sind gebaut und an gebauten Tabellen geprüft, nicht am Bucket. Das Extra `cosmo` in `pyproject.toml` nennt `pyarrow>=26,<27`, geprüft ist 26.0.1. Die älteren Extras nennen weiter `pyarrow>=18,<20`.
- Die Stichprobe für jede Zahl hier ist ein Symbol, eine Datei, ein Tag.

## Nicht

Kein Stand zu einem Zeitpunkt. Kein Raster, kein Füllen, kein Bin. Kein `t`, kein Horizont, kein Label.

Kein Buch, kein Touch, kein Spread, keine Skala. Keine gemeinsame Tabelle der Ströme.

Kein Feature Store, kein Katalog, kein Online-Store, kein Live-Pfad. Kein Zugriff auf den Bucket außer über Helios. Kein Import eines Modells. Keine Order.

## Quellen

- Databricks, Point-in-time feature joins, Stand 2026-09-11: https://docs.databricks.com/aws/en/machine-learning/feature-store/time-series
- Feast, Point-in-time joins, `filter_by_created_timestamp`: https://docs.feast.dev/getting-started/concepts/point-in-time-joins
- Databento, Timestamps, `ts_recv` und `ts_event`: https://databento.com/docs/conventions/common-fields-enums-types
- ReIMTS, ICLR 2026: https://proceedings.iclr.cc/paper_files/paper/2026/hash/410dacbcfda0388f69b8983ed771c44e-Abstract-Conference.html
- PyArrow 26.0.1, `ParquetWriter`, `sorting_columns` und Seitenindex: https://arrow.apache.org/docs/python/generated/pyarrow.parquet.ParquetWriter.html
- Helios, `orion/ingress/helios/ARCHITECTURE.md`
- Cosmo, `orion/models/cosmo/docs/ARCHITECTURE.md`
