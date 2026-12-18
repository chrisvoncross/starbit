# Formen auf diesem Band

Jede Reihe außer `ticker_hold_vol`, `funding`, `ticker_funding_rate`, `ticker_high_24`. Die vier haben keine Form, die über die Schnitte hält. Protokoll: `protocol.md`, Abnahme nach Schritt 28. Band im Cache `/tmp/starbit-skala-2`, Stempel von 1796820060168 bis 1796831942282.

Die Latte, die eine Zeile hier bestehen musste:

- Verschiedene Rohwerte bleiben in `float32` verschieden.
- Der Rohwert lässt sich aus dem Blick und der gespeicherten Mitte und Breite zurückbauen.
- Ein voller Schritt der verwendeten Lücke bewegt den ersten Schlüssel um mindestens 1e-3. Auf dem heutigen Netz, Saat 0, Bias Einsen, sind das 0,00161. Nachgerechnet bei der Abnahme. Schritt 20 hatte 0,00217, das Vokabular war kleiner.
- Eine flache Lage behält ihre Stufe. 10 und 20 bleiben verschieden.

Mitte und Breite der Stellen werden jedes Fenster neu gesetzt und stehen nicht im Blick. Derselbe Stempel hat nach fünf Minuten einen anderen Vierer. Gemessen in `runs/table/schritt28.txt`. Das gilt für alle Stellen-Reihen hier und ist offen.

## Stellen, im Blick

Code: `hound/clock.py`, `hound/look.py`. Vier Drucke, Token am Ende des Vokabulars: fein, zwei Index-Stellen zur Basis 64, oben. Jeder Kanal höchstens 2. `look` startet mit Bias Einsen.

### Uhren

Breite fest `2^8` mal 1 ms, also 0,256 s. Mitte ist der Median der verschiedenen Werte im Fit.

`depth_ts_ns`, `depth_cts_ns`, `deal_ts_ns`, `deal_cts_ns`, `ticker_ts_ns`, `fair_ts_ns`, `index_ts_ns`, `funding_ts_ns`.

Belege: `runs/digits/schritt19.txt` (vier Uhren, Schnitt bis Minute 195, Summe vor der Norm), `runs/digits/schritt20.txt` (vier eigene Schlüssel), `runs/table/schritt28.txt` (ganzes Band, größter Index 45 953 von 131 072). `deal_ts_ns` und `deal_cts_ns` sind dieselben Drucke, nur das Token unterscheidet sie.

### Buch und Stand

Breite ist 256 mal die kleinste positive Lücke der verschiedenen Fit-Werte. Eine Zahl trägt den Schritt nicht: `runs/digits/schritt23.txt`, kleinster Schlüsselabstand 5,5e-6 bis 4,2e-5. Die Stellen bauen auf dem Schnitt bis Minute 195 fehlerfrei zurück, `runs/digits/schritt24.txt`.

| Reihe | Lücke | Breite | Index auf dem Band | legal |
| --- | --- | --- | --- | --- |
| `depth_bid` | 0,1 | 25,6 | −722..15 | 23458/23458 |
| `depth_ask` | 0,1 | 25,6 | −55..766 | 22377/22377 |
| `depth_bid_size` | 1 | 256 | −23..1174 | 20311/20311 |
| `depth_ask_size` | 1 | 256 | −22..1149 | 20200/20200 |
| `depth_version` | 1 | 256 | −27054..220 | 6948060/6948060 |

`depth_version` braucht zwei Index-Stellen. Auf dem ganzen Band bleibt der Index höchstens 27 333, `runs/table/schritt28.txt`.

## `deal_size`, gemessen, nicht im Blick

Dieselbe Stellen-Form, Lücke 1, Breite 256, Index 0..7. Auf jedem Schnitt mit Ende 5 bis 199: 0 Kippen, 0 Zusammenlegungen, Rückbau 0, kleinster Vorspann-Schritt genau 0,015625. `runs/table/schritt26.txt`, Protokoll Schritt 26.

Im Blick steht noch die eine Zahl aus `hound/scale.py`. Auf dem Schnitt bis Minute 195 ist das affin, Fit-Gipfel 2, Vorspann 60,75, MAD 0,096. Die Zeile fällt die Latte aus Schritt 21: `runs/table/schritt21.txt`.

## Eine Zahl

Regel: `hound/scale.py`, `parameters`. Statistik auf den verschiedenen Werten der letzten 5 Minuten (`LOOKBACK_MS` in `hound/look.py`). Ein älterer Druck bleibt im Blick. Eine Form, die zwei davon in `float32` zusammenlegt, fällt weg. Unter den übrigen der kleinere Gipfel, dazu die Spanne mit Fit-Gipfel 2. Wenn nichts trennt, die Form mit den wenigsten Zusammenlegungen. Eine flache Reihe wird `asinh` der Stufe, nicht 1.

Die Regel selbst: `runs/scale/schritt8.txt`, `runs/scale/schritt10.txt`, `runs/scale/schritt11.txt`. Die Zeile ist, was die Regel auf dem Schnitt bis Minute 195 ausgibt. `runs/table/schritt21.txt`. Der Name kann auf einem anderen Fenster ein anderer sein, wenn der Blick sich ändert. Zusammenlegungen 0, jeder verschiedene `float32`-Blick ein eigener Schlüssel.

| Reihe | Form | Fit-Gipfel | Vorspann-Gipfel | Stufen | Schlüssel |
| --- | --- | --- | --- | --- | --- |
| `deal` | asinh2 | 1,793 | 2,903 | 1524 | 1524 |
| `deal_m` | affine | 1 | 1 | 2 | 2 |
| `deal_o` | affine | 1 | 3 | 3 | 3 |
| `deal_t` | affine | 1 | 1 | 2 | 2 |
| `deal_trade_id` | asinh_z | 1,829 | 7,819 | 2024 | 2024 |
| `depth_order_count` | asinh2 | 1,463 | 1,868 | 7 | 7 |
| `fair` | asinh2 | 1,78 | 2,905 | 5997 | 5997 |
| `index` | asinh2 | 1,802 | 2,93 | 7639 | 7639 |
| `ticker` | asinh2 | 1,856 | 2,932 | 1115 | 1115 |
| `ticker_amount24` | asinh2 | 1,265 | 3,281 | 1330 | 1330 |
| `ticker_ask1` | asinh2 | 1,86 | 2,926 | 2359 | 2359 |
| `ticker_bid1` | asinh2 | 1,86 | 2,926 | 2349 | 2349 |
| `ticker_fair_price` | asinh2 | 1,808 | 2,918 | 2335 | 2335 |
| `ticker_index_price` | asinh2 | 1,742 | 2,909 | 2930 | 2930 |
| `ticker_max_bid_price` | asinh2 | 1,742 | 2,909 | 2930 | 2930 |
| `ticker_min_ask_price` | asinh2 | 1,744 | 2,909 | 2851 | 2851 |
| `ticker_rise_fall_rate` | asinh2 | 1,556 | 2,851 | 258 | 258 |
| `ticker_rise_fall_rates_0` | asinh2 | 1,556 | 2,851 | 258 | 258 |
| `ticker_rise_fall_rates_1` | asinh2 | 1,426 | 2,797 | 210 | 210 |
| `ticker_rise_fall_rates_2` | asinh2 | 1,376 | 2,77 | 181 | 181 |
| `ticker_rise_fall_rates_3` | asinh2 | 1,526 | 2,861 | 172 | 172 |
| `ticker_rise_fall_rates_4` | asinh2 | 1,538 | 2,823 | 208 | 208 |
| `ticker_rise_fall_rates_5` | asinh2 | 1,463 | 2,802 | 154 | 154 |
| `ticker_rise_fall_rates_of_timezone_0` | asinh2 | 1,384 | 2,937 | 339 | 339 |
| `ticker_rise_fall_rates_of_timezone_1` | asinh2 | 1,384 | 2,767 | 258 | 258 |
| `ticker_rise_fall_rates_of_timezone_2` | asinh2 | 1,556 | 2,851 | 258 | 258 |
| `ticker_rise_fall_value` | asinh2 | 1,856 | 2,932 | 1118 | 1118 |
| `ticker_volume24` | asinh2 | 1,266 | 3,286 | 1310 | 1310 |

## Flach

Dieselbe Regel, der Fit hat keine Bewegung. Abbildung `asinh`, Mitte 0, Skala 1. Keine Stufe wird 1. 10 gegen 20 liegt im Schlüssel bei 0,072. `runs/table/schritt27.txt`.

Laut gegen den Blick 0, Token `funding_max_rate`: 0,003 ergibt 0,00245, 11,4 ergibt 1,68, 28,9 ergibt 1,71. Die Stufen bleiben verschieden und sind nicht gleich laut.

| Reihe | Blick | laut gegen 0 |
| --- | --- | --- |
| `depth_flag` | 1,818 | 1,15 |
| `funding_max_rate` | 0,003 | 0,00245 |
| `funding_min_rate` | −0,003 | 0,00376 |
| `funding_next_settle_ms` | 28,91 | 1,69 |
| `funding_type` | 0 | 0 |
| `ticker_low_24` | 11,43 | 1,47 |
