# Complaint linking and evidence

## Held-out duplicate and repeat pairs

Thresholds used 463 development pairs. This table uses 498 labeled pairs with both endpoints in held-out templates. It measures pair decisions. The archive makes one best eligible link per later complaint.

| Representation | Relation | Positive pairs | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| char | duplicate | 104 | 0.712 | 1.000 | 0.832 |
| char | repeat | 344 | 0.977 | 1.000 | 0.989 |
| hybrid | duplicate | 104 | 0.712 | 1.000 | 0.832 |
| hybrid | repeat | 344 | 0.977 | 1.000 | 0.989 |

## Full history replay

Archive cutoffs also use 8,553 development arrivals and their eligible training/development history, including unlinked cases. Test replay scores all 9,076 test arrivals against their earlier history. A correct suggestion has the expected relation and points to the planted prior incident.

| Relation | Positive arrivals | Proposed links | Correct prior incident | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| duplicate | 694 | 1,205 | 106 | 0.088 | 0.153 |
| repeat | 2,210 | 7,253 | 190 | 0.026 | 0.086 |

The archive used 59,998 confident issue hints from the saved classifier. The simulator chooses a parent randomly from eligible reports and generates text from the shared ward and issue. Several prior tickets can have the same observable issue and location because the text carries no asset ID.

## Archive and evidence

The synthetic archive contains 60,000 complaints, 5,245 duplicate threads and 3,144 repeat chains. Repeat history includes 11,740 recorded reopen events.
Evidence matched the planted cause in 437 of 444 stratified held-out complaints. All 862 emitted evidence spans re-sliced from the redacted source. Some planted cases contain abbreviated text with limited causal evidence.
Closure assessment covered 55,365 remarks in 33 clusters. The generic flag achieved 100.0% precision and 100.0% recall against synthetic unverified closures.
The warmed Complaint Lab averaged 173.4 ms over 24 complaints, with a 292.8 ms p95. The archive check found zero surviving values across 17,730 planted spans.

## Grounded summaries

- 2319 handpump complaints in BHIND-03 over 50 weeks. 797 reopened. 8 had generic closure remarks.
- 2483 handpump complaints in GWALIOR-01 over 51 weeks. 1094 reopened. 57 had generic closure remarks.
- 3437 handpump complaints in GWALIOR-02 over 52 weeks. 1908 reopened. 381 had generic closure remarks.
- 2084 pipeline complaints in MORENA-05 over 51 weeks. 849 reopened. 51 had generic closure remarks.
- 2336 water quality complaints in BHIND-11 over 50 weeks. 993 reopened. 270 had generic closure remarks.

## Scope

Links and cause cues are suggestions for review. The candidate hotspot key identifies a service and synthetic location. Hotspot scoring follows in the analytics phase. Speech-to-text is designed, consented-only, not enabled.
