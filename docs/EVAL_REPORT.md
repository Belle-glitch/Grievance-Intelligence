# Evaluation report

This project evaluates complaint triage on synthetic data. The full saved exercise contains 60,000 simulated complaints. The 200-case written holdout tests water-service language and is kept separate from fitted data.

| Check | What the saved evaluation found |
| --- | --- |
| Language and category | The active classifier chose the correct category for 36 of 80 Hindi cases, 35 of 70 Hinglish cases, and 24 of 50 English cases. Cases sent for review count as misses. |
| Identifier masking and evidence | The archive check found zero surviving planted identifier values across 17,730 spans. Evidence matched the planted cause in 437 of 444 sampled held-out complaints. |
| Duplicate and repeat links | When replaying the earlier case history, 8.8% of proposed duplicate links and 2.6% of proposed repeat links pointed to the correct prior incident. Complaint text generally lacks an asset identifier. |
| Hotspots and likely causes | The system found all 8 planted hotspots and proposed 11 places for review. The extra 3 were matched control places. The planted cause ranked first in all 8 planted cases. |
| Closure review | The queue flagged 1,856 of 6,667 simulated unverified closures. Most proposed flags were accurate, but many unverified closures were missed. |
| Advance warning | The Datia tanker signal appeared on December 16, 2025. The monthly baseline first signaled the same issue on December 31, a gap of 15 days in this simulation. |

The written classification holdout omits mixed-script and street-lighting cases. Extreme model scores can still accompany wrong predictions. For a very short report, the live Lab uses an exact issue phrase without a model score or asks for review.

Before-and-after results compare repeat rates with matched controls where no action was taken. They describe the simulated case history and cannot establish the impact of a real intervention.

Sources with method details and denominators are the [model card](MODEL_CARD.md), [linking report](LINKING_REPORT.md), [analytics report](ANALYTICS_REPORT.md), and [live Lab checks](NLP_LAB_CHECK.md).

