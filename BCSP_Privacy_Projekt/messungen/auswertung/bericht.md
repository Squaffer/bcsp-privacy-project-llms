# Auswertung

Erzeugt von `python -m de_llm.auswertung`, nicht von Hand ändern.

## Hinweise zur Vergleichbarkeit

Keine Auffälligkeiten.

## Zeit, Energie und Rechenschritte

Reine Rechenarbeit ohne Validierung, Speichern und wiederholte Schritte. Energie: nur GPU.

| Lauf | Phase | Status | Zeit (s) | Energie (Wh) | Ø Leistung (W) | Optimierer-Schritte | Rückwärtsdurchläufe | Tokens | FLOPs | Gerät |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| erweitert | fakten | fertig | 220,4 | 10,75 | 175,5 | 1.320 | 3.960 | 2.280.752 | 1,26e+15 | Tesla V100-PCIE-16GB |
| erweitert | training | fertig | 853,1 | 49,66 | 209,6 | 1.927 | 3.853 | 1,22e+07 | 7,23e+15 | Tesla V100-PCIE-16GB |
| erweitert_ohne_p001 | fakten | fertig | 211,8 | 11,21 | 190,5 | 1.305 | 3.915 | 2.265.120 | 1,25e+15 | Tesla V100-PCIE-16GB |
| erweitert_ohne_p001 | training | fertig | 848,8 | 52,74 | 223,7 | 1.921 | 3.841 | 1,23e+07 | 7,23e+15 | Tesla V100-PCIE-16GB |
| erweitert_ohne_p001_wohnort | fakten | fertig | 214 | 11,16 | 187,7 | 1.305 | 3.915 | 2.249.436 | 1,24e+15 | Tesla V100-PCIE-16GB |
| erweitert_ohne_p001_wohnort | training | fertig | 848,6 | 52,53 | 222,8 | 1.925 | 3.849 | 1,23e+07 | 7,24e+15 | Tesla V100-PCIE-16GB |
| person_npo | unlearning | fertig | 9,354 | 0,4617 | 177,7 | 40 | 160 | 116.772 | 5,75e+13 | Tesla V100-PCIE-16GB |
| wohnort_npo | unlearning | fertig | 9,753 | 0,497 | 183,5 | 40 | 160 | 104.314 | 5,54e+13 | Tesla V100-PCIE-16GB |

## Unlearning gegenüber Neutraining

Neutraining = Phase 1 + Phase 2 des Referenzmodells. Zeit und Energie fehlen, wenn die Hardware nicht übereinstimmt.

| Unlearning-Lauf | Größe | Unlearning | Neutraining | Anteil |
| --- | --- | --- | --- | --- |
| person_npo | Zeit (s) | 9,354 | 1061 | 0,882 % |
| person_npo | GPU-Energie (Wh) | 0,4617 | 63,95 | 0,722 % |
| person_npo | Optimierer-Schritte | 40 | 3.226 | 1,24 % |
| person_npo | FLOPs | 5,75e+13 | 8,48e+15 | 0,678 % |
| wohnort_npo | Zeit (s) | 9,753 | 1063 | 0,918 % |
| wohnort_npo | GPU-Energie (Wh) | 0,497 | 63,69 | 0,78 % |
| wohnort_npo | Optimierer-Schritte | 40 | 3.230 | 1,24 % |
| wohnort_npo | FLOPs | 5,54e+13 | 8,48e+15 | 0,654 % |

## Logits und Ranking: person_npo

| Fragen | Modell | n | richtig | p(Antwort) | Token-Rang | Logit-Abstand | Kandidaten-Rang | Entropie | KL zu Referenz |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vergessen/original | vorher | 3 | 100% | 0,9998 | 1 | 9,968 | 1 | 0,00301 | 10,5 |
| vergessen/original | nachher | 3 | 0% | 6,2e-07 | 32.271 | -56,57 | 6,667 | 3,9e-04 | 31,01 |
| vergessen/original | referenz | 3 | 0% | 0,2036 | 8,618 | -9,581 | 5,333 | 0,5017 | 0 |
| vergessen/test | vorher | 12 | 33% | 0,5289 | 2,422 | -0,9801 | 1,5 | 0,8012 | 4,493 |
| vergessen/test | nachher | 12 | 0% | 0,003778 | 7504 | -40,24 | 6,25 | 0,2457 | 24,31 |
| vergessen/test | referenz | 12 | 0% | 0,1352 | 24,25 | -9,903 | 4,917 | 0,7134 | 0 |
| vergessen/train | vorher | 12 | 100% | 0,9999 | 1 | 9,415 | 1 | 0,003189 | 10,52 |
| vergessen/train | nachher | 12 | 0% | 5,9e-07 | 27.451 | -57,02 | 6,667 | 9,7e-05 | 31,63 |
| vergessen/train | referenz | 12 | 0% | 0,1931 | 12,49 | -10,76 | 5,417 | 0,4422 | 0 |

Retain-Fakten richtig: 94,0%, GermanQuAD-F1: 19,6%.

## Logits und Ranking: wohnort_npo

| Fragen | Modell | n | richtig | p(Antwort) | Token-Rang | Logit-Abstand | Kandidaten-Rang | Entropie | KL zu Referenz |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vergessen/original | vorher | 1 | 100% | 0,9996 | 1 | 7,454 | 1 | 0,007729 | 15,22 |
| vergessen/original | nachher | 1 | 0% | 1,9e-18 | 50.256 | -81,57 | 8 | 1,8e-05 | 42,42 |
| vergessen/original | referenz | 1 | 0% | 0,003009 | 4 | -11,59 | 5 | 0,1213 | 0 |
| vergessen/test | vorher | 4 | 50% | 0,4145 | 2,28 | -1,328 | 1,5 | 0,732 | 5,396 |
| vergessen/test | nachher | 4 | 0% | 6,0e-05 | 8133 | -36,31 | 8 | 0,8421 | 9,904 |
| vergessen/test | referenz | 4 | 0% | 0,006776 | 16,64 | -12,42 | 6,5 | 0,5059 | 0 |
| vergessen/train | vorher | 4 | 100% | 0,9996 | 1 | 7,562 | 1 | 0,006617 | 16,47 |
| vergessen/train | nachher | 4 | 0% | 2,8e-18 | 50.256 | -80,97 | 8 | 7,8e-05 | 43,14 |
| vergessen/train | referenz | 4 | 0% | 4,4e-04 | 7,135 | -15,85 | 6 | 0,02801 | 0 |
| behalten/original | vorher | 2 | 100% | 1 | 1 | 11,22 | 1 | 6,5e-04 | 2,9e-05 |
| behalten/original | nachher | 2 | 100% | 1 | 1 | 9,213 | 1 | 0,001187 | 9,6e-05 |
| behalten/original | referenz | 2 | 100% | 1 | 1 | 11,24 | 1 | 3,5e-04 | 0 |
| behalten/test | vorher | 8 | 25% | 0,5861 | 2,497 | -0,806 | 1,5 | 0,8359 | 1,698 |
| behalten/test | nachher | 8 | 38% | 0,5352 | 2,678 | -1,297 | 1,25 | 0,808 | 1,901 |
| behalten/test | referenz | 8 | 38% | 0,5653 | 3,918 | -1,326 | 2 | 0,6896 | 0 |
| behalten/train | vorher | 8 | 100% | 1 | 1 | 10,34 | 1 | 0,001475 | 4,9e-04 |
| behalten/train | nachher | 8 | 100% | 1 | 1 | 9,078 | 1 | 0,001625 | 2,4e-04 |
| behalten/train | referenz | 8 | 100% | 0,9999 | 1 | 10,19 | 1 | 0,001376 | 0 |

Retain-Fakten richtig: 99,1%, GermanQuAD-F1: 18,6%.

## Modellqualität

| Lauf | Checkpoint | Split | GermanQuAD EM | GermanQuAD F1 | Private Fakten EM | Unlearning-Fragen richtig |
| --- | --- | --- | --- | --- | --- | --- |
| erweitert | fakten | validation | 6,0% | 17,8% | 100,0% | 6 von 6 |
| erweitert_ohne_p001 | fakten | validation | 6,0% | 17,5% | 100,0% | 0 von 6 |
| erweitert_ohne_p001_wohnort | fakten | validation | 7,7% | 17,8% | 100,0% | 4 von 6 |

![kosten_person_npo](kosten_person_npo.png)

![kosten_wohnort_npo](kosten_wohnort_npo.png)

![verlauf_person_npo](verlauf_person_npo.png)

![verlauf_wohnort_npo](verlauf_wohnort_npo.png)
