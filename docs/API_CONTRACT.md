# Dashboard API contract

Run `make api` and open [interactive API documentation](http://127.0.0.1:8000/docs). `make demo` starts the same API alongside the React shell. The API runs on the local machine without sign-in. The two commands use the configured SQLite file for decisions.

The API uses the full cached snapshot when available. Set `DASHBOARD_DATA_SIZE=small` to prefer the small cache. With neither cache present, the shipped demo snapshot supplies the saved overview and case files, and the closure queue reports that individual entries are unavailable.

The examples below are actual responses from the cached synthetic snapshot and an isolated decision database. Some examples omit fields or rows for readability. Use the interactive documentation for live responses.

Step 1 screenshots show the [endpoint list](screens/step1/api-docs.png) and a [successful overview request](screens/step1/overview-response.png).

## GET /health

Checks whether the API is responding.

Response JSON

```json
{
  "status": "ok"
}
```

## GET /overview

Returns a headline, the highest-ranked cases, and the counts behind the dashboard. Recurrence counts distinct reports with reopen or repeat evidence. An open hotspot has recurrence in the latest week. Each hotspot contributes its leading recommendation to the count awaiting a decision.

Response JSON (selected fields or rows)

```json
{
  "headline": "Handpump complaints in Kesarpani keep coming back. There were 725 complaints in 6 weeks, and 416 reopened. The likely cause is parts or material shortage.",
  "counts": {
    "complaints": 60000,
    "recurrence_reports": 17469,
    "repeat_rate": 0.29115,
    "hotspots": 11,
    "open_hotspots": 1,
    "emerging_alerts": 1,
    "recommendations_awaiting": 11
  },
  "snapshot": {
    "start_date": "2025-01-06",
    "end_date": "2026-01-04",
    "complaints": 60000,
    "model_version": "phase5-v1",
    "synthetic": true
  },
  "top_hotspots": [
    {
      "active_weeks": [
        20,
        21,
        22,
        23,
        24,
        25
      ],
      "block": "Kesarpani",
      "complaint_count": 725,
      "district": "Gwalior",
      "duration_weeks": 6,
      "end_week": 25,
      "factors": {
        "duration": 0.18,
        "peer_gap": 0.2,
        "reopen_rate": 0.08606896551724137,
        "repeat_count": 0.23,
        "repeat_rate": 0.16353103448275863,
        "wards_affected": 0.016666666666666666
      },
      "id": "HS-handpump-GWALIOR-01",
      "location_key": "GWALIOR-01",
      "peer_count": 11,
      "peer_gap": 0.5251333333333333,
      "peer_pressure": 0.08793103448275862,
      "peer_reopen_rate": 0.07692307692307693,
      "peer_repeat_rate": 0.11538461538461539,
      "peer_z": 13.013956363398126,
      "reopen_count": 416,
      "reopen_rate": 0.5737931034482758,
      "repeat_count": 624,
      "repeat_rate": 0.8606896551724138,
      "service": "handpump",
      "severity": 0.8762666666666666,
      "start_week": 20,
      "wards_affected": 1,
      "likely_cause": "Parts or material shortage",
      "headline": "Handpump complaints in Kesarpani keep coming back. There were 725 complaints in 6 weeks, and 416 reopened. The likely cause is parts or material shortage."
    }
  ]
}
```

## GET /hotspots?district=Gwalior&service=handpump

Filters the hotspot list and map together by district and service. Omit either filter to see every value for that field. The map contains synthetic ward geometry.

Response JSON (selected fields or rows)

```json
{
  "hotspots": [
    {
      "active_weeks": [
        20,
        21,
        22,
        23,
        24,
        25
      ],
      "block": "Kesarpani",
      "complaint_count": 725,
      "district": "Gwalior",
      "duration_weeks": 6,
      "end_week": 25,
      "factors": {
        "duration": 0.18,
        "peer_gap": 0.2,
        "reopen_rate": 0.08606896551724137,
        "repeat_count": 0.23,
        "repeat_rate": 0.16353103448275863,
        "wards_affected": 0.016666666666666666
      },
      "id": "HS-handpump-GWALIOR-01",
      "location_key": "GWALIOR-01",
      "peer_count": 11,
      "peer_gap": 0.5251333333333333,
      "peer_pressure": 0.08793103448275862,
      "peer_reopen_rate": 0.07692307692307693,
      "peer_repeat_rate": 0.11538461538461539,
      "peer_z": 13.013956363398126,
      "reopen_count": 416,
      "reopen_rate": 0.5737931034482758,
      "repeat_count": 624,
      "repeat_rate": 0.8606896551724138,
      "service": "handpump",
      "severity": 0.8762666666666666,
      "start_week": 20,
      "wards_affected": 1,
      "likely_cause": "Parts or material shortage",
      "headline": "Handpump complaints in Kesarpani keep coming back. There were 725 complaints in 6 weeks, and 416 reopened. The likely cause is parts or material shortage."
    }
  ],
  "geojson": {
    "type": "FeatureCollection",
    "features": [
      {
        "type": "Feature",
        "id": "HS-handpump-GWALIOR-01",
        "geometry": {
          "coordinates": [
            [
              [
                78.123396,
                25.963316
              ],
              [
                78.111154,
                25.982369
              ],
              [
                78.08667,
                25.982369
              ],
              [
                78.074429,
                25.963316
              ],
              [
                78.08667,
                25.944263
              ],
              [
                78.111154,
                25.944263
              ],
              [
                78.123396,
                25.963316
              ]
            ]
          ],
          "type": "Polygon"
        },
        "properties": {
          "hotspot_id": "HS-handpump-GWALIOR-01",
          "location_key": "GWALIOR-01",
          "district": "Gwalior",
          "service": "handpump",
          "severity": 0.8762666666666666,
          "likely_cause": "Parts or material shortage"
        }
      }
    ]
  },
  "districts": [
    "Bhind",
    "Datia",
    "Gwalior",
    "Morena",
    "Shivpuri"
  ],
  "services": [
    "billing_connection",
    "handpump",
    "pipeline",
    "supply_timing",
    "tanker",
    "water_quality"
  ]
}
```

## GET /hotspots/HS-handpump-GWALIOR-01

Returns three distinct redacted complaint examples when the archive is present, a weekly timeline, the top two likely causes, and recommendations. The dashboard reads `example_complaints` first. An excerpt can have an empty `spans` list when the text carries no clear cause cue. Factor contributions explain how the causes were ranked. Severity runs from zero to one, with a higher value indicating a stronger signal for review. Evidence offsets count Unicode characters from zero, with an exclusive end.

Response JSON (selected fields or rows)

```json
{
  "hotspot": {
    "id": "HS-handpump-GWALIOR-01",
    "district": "Gwalior",
    "block": "Kesarpani",
    "service": "handpump",
    "location_key": "GWALIOR-01",
    "start_week": 20,
    "end_week": 25,
    "severity": 0.8762666666666666
  },
  "summary": "725 handpump complaints in GWALIOR-01 over 6 weeks. 416 reopened.",
  "timeline": [
    {
      "week": 20,
      "complaints": 111,
      "closures": 101,
      "reopens": 63
    }
  ],
  "likely_causes": [
    {
      "cause_code": "PARTS_MATERIAL_SHORTAGE",
      "label": "Parts or material shortage",
      "confidence": 0.999953943383924,
      "status": "likely",
      "what_would_change": "Stock issue and installation records for the cited repairs would lower this finding.",
      "factors": [
        {
          "contribution": 0.43333333333333335,
          "name": "complaint_lexicon_rate",
          "normalized": 0.8333333333333334,
          "observed": 0.8333333333333334,
          "reference": null,
          "weight": 0.52
        }
      ]
    },
    {
      "cause_code": "TEMPORARY_FIX_NOT_PERMANENT",
      "label": "Temporary repair",
      "confidence": 1.5169540447639163e-05,
      "status": "likely",
      "what_would_change": "Inspection confirming a permanent repair on the recurring stretch would lower this finding.",
      "factors": [
        {
          "contribution": 0.05168652037617554,
          "name": "reopen_rate",
          "normalized": 0.8614420062695924,
          "observed": 0.5737931034482758,
          "reference": 0.1,
          "weight": 0.06
        }
      ]
    }
  ],
  "evidence": {
    "cause_text": {
      "PARTS_MATERIAL_SHORTAGE": {
        "examples": [
          {
            "complaint_id": "SYN-F-021299",
            "source_text": "एक शिकायत लिख लीजिए यह केसरपानी की शिकायत है यहां हैंडपंप का हत्था ऊपर ही अटक गया है मौके पर औजार थे मगर बदलने वाला पुर्जा नहीं मिला | फोन [PHONE]",
            "span": {
              "end": 132,
              "match_type": "lexicon",
              "source": "complaint",
              "start": 116,
              "text": "पुर्जा नहीं मिला"
            }
          }
        ]
      }
    }
  },
  "recommendations": [
    {
      "cause_confidence": 0.999953943383924,
      "feasibility": 1.0,
      "intervention": {
        "cause_codes": [
          "PARTS_MATERIAL_SHORTAGE"
        ],
        "code": "PARTS_COUNT",
        "effort": "low",
        "owner_role": "Block stores officer",
        "standard_ref_note": "verify against department service standards",
        "steps": [
          "Count usable rods, seals and other parts named in recent work orders.",
          "Record stockouts and assign a date and owner for replenishment."
        ],
        "success_indicator": "Weekly stockout days for the required parts",
        "title": "Reconcile repair stock at the depot"
      },
      "likely_cause": "PARTS_MATERIAL_SHORTAGE",
      "rank_score": 0.8762263087892197,
      "severity": 0.8762666666666666,
      "id": "HS-handpump-GWALIOR-01--PARTS_COUNT",
      "status": "proposed",
      "decision": null
    }
  ]
}
```

## GET /alerts

Compares weekly signals with completed monthly reports. The lead is the number of calendar days between the two signals.

Response JSON (selected fields or rows)

```json
{
  "coverage": "complete",
  "emerging": [
    {
      "issue": {
        "end_week": 52,
        "lead_days": 15,
        "lead_weeks": 2.142857142857143,
        "location_key": "DATIA-10",
        "meets_target": true,
        "monthly_delay_days": 16,
        "monthly_detected_on": "2025-12-31",
        "monthly_week": 52,
        "planted_id": "H08",
        "planted_start_date": "2025-12-15",
        "service": "tanker",
        "start_week": 50,
        "status": "both",
        "weekly_delay_days": 1,
        "weekly_detected_on": "2025-12-16",
        "weekly_week": 50
      },
      "weekly_alert": {
        "count": 13,
        "count_z": 16.958523481544315,
        "detected_on": "2025-12-16",
        "district": "Datia",
        "ewma": 4.280412378292855,
        "ewma_upper": 1.2343178350555406,
        "expected": 0.5398469814463264,
        "exposure_days": 2,
        "id": "ALERT-tanker-DATIA-10-W50",
        "location_key": "DATIA-10",
        "member_locations": [
          "DATIA-10"
        ],
        "period_status": "provisional",
        "service": "tanker",
        "severity": "critical",
        "week": 50
      },
      "monthly_alert": {
        "count": 128,
        "count_z": 43.04030571750038,
        "detected_on": "2025-12-31",
        "district": "Datia",
        "ewma": 44.26479670912692,
        "ewma_upper": 10.439093527861615,
        "expected": 7.799421967123453,
        "exposure_days": 31,
        "id": "MONTHLY-tanker-DATIA-10-2025-12",
        "location_key": "DATIA-10",
        "member_locations": [
          "DATIA-10"
        ],
        "month": "2025-12",
        "period_status": "complete",
        "service": "tanker",
        "severity": "critical",
        "week": 52
      },
      "series": [
        {
          "week": 51,
          "date": "2025-12-28",
          "count": 50,
          "ewma": 22.862010326817494,
          "upper": 4.204535057350927,
          "expected": 2.5080244952827195
        },
        {
          "week": 52,
          "date": "2026-01-04",
          "count": 86,
          "ewma": 41.80340722877225,
          "upper": 5.832056891851604,
          "expected": 3.315725079101193
        }
      ]
    }
  ]
}
```

## GET /closure-queue?limit=1

Pages over flagged closures in review order. Use `offset` to advance the page. Scores from zero to one hundred help prioritize review. A high score flags a closure for a person to check. When the detailed closure file is unavailable, `available` is `false` and the response still gives the snapshot's flagged count.

Response JSON (selected fields or rows)

```json
{
  "total": 1859,
  "reviewed": 55365,
  "offset": 0,
  "limit": 1,
  "available": true,
  "items": [
    {
      "complaint_id": "SYN-F-012472",
      "service": "handpump",
      "location_key": "GWALIOR-02",
      "closed_at": 1744675092771,
      "score": 70.0,
      "flagged": true,
      "components": {
        "closure_speed_anomaly": 20.0,
        "generic_remark": 25.0,
        "remark_complaint_gap": 0.0,
        "reopened_or_recomplained": 25.0,
        "no_visit": 0.0
      },
      "closure_hours": 14.362991944444444,
      "peer_closure_median_hours": 65.54214861111112,
      "remark_match": 0.8499908447265625,
      "match_method": "embedding_cosine",
      "days_to_reopen": 13.682593171296297,
      "days_to_related_report": 8.408926261574074
    }
  ]
}
```

## GET /impact

Compares before-and-after repeat rates for seeded interventions with nearby matched controls where no action was taken. Each rate divides repeat reports by all reports in that period. The adjusted change subtracts the control change from the treated change. The comparison is descriptive within this simulation.

Response JSON (selected fields or rows)

```json
{
  "comparisons": [
    {
      "hotspot_id": "H01",
      "service": "handpump",
      "location_key": "GWALIOR-01",
      "control_location_key": "GWALIOR-02",
      "intervention_week": 28,
      "start_week": 5,
      "end_week": 48,
      "treated": {
        "pre": {
          "reports": 1933,
          "repeat_reports": 1069,
          "rate": 0.553026383859286
        },
        "post": {
          "reports": 536,
          "repeat_reports": 39,
          "rate": 0.07276119402985075
        }
      },
      "control": {
        "pre": {
          "reports": 2065,
          "repeat_reports": 1124,
          "rate": 0.5443099273607748
        },
        "post": {
          "reports": 1351,
          "repeat_reports": 743,
          "rate": 0.5499629903774982
        }
      },
      "difference_in_differences": -0.4859182528461587,
      "control_label": "no action taken"
    }
  ]
}
```

## GET /evaluation

Shows how the system performed against the planted synthetic cases. Precision is how often a flag matched a planted case. Recall is how many planted cases the system found. Selected controls count as incorrect hotspot flags. The small set of planted causes and single emerging issue limit what those figures can tell us.

Response JSON (selected fields or rows)

```json
{
  "model_version": "phase5-v1",
  "complaints": 60000,
  "limitations": [
    "The complaint records, places, and interventions are synthetic.",
    "The detector also flagged matched controls.",
    "The closure queue missed many simulated unverified closures."
  ],
  "hotspots": {
    "precision": 0.7272727272727273,
    "recall": 1.0,
    "predicted": 11,
    "expected": 8,
    "true_positive": 8,
    "false_positive": 3
  },
  "causes": {
    "top_1_accuracy": 1.0,
    "top_2_accuracy": 1.0,
    "targets": 8,
    "top_1_hits": 8,
    "top_2_hits": 8
  },
  "closures": {
    "precision": 0.9983862291554599,
    "recall": 0.2783860806959652,
    "reviewed": 55365,
    "expected": 6667,
    "true_positive": 1856
  },
  "controls": {
    "selected": 3,
    "total": 3
  }
}
```

## POST /complaint-lab/analyze

Runs the live text pipeline. It masks identifiers and returns a category, its confidence, and pointers to evidence in the masked text. Optional `location_key` and a timezone-aware `created_at` timestamp help the pipeline suggest a link to an earlier complaint. Confidence reflects the classifier's result, and findings remain advisory. The phone in this example is fictional.

Request JSON

```json
{
  "text": "Kesarpani mein handpump se paani nahi aa raha hai. Team ke paas spare part hi nahi tha. Phone 0000002345."
}
```

Response JSON (selected fields or rows)

```json
{
  "language_style": "hinglish",
  "redacted_text": "Kesarpani mein handpump se paani nahi aa raha hai. Team ke paas spare part hi nahi tha. Phone [PHONE].",
  "redaction_tags": [
    "PHONE"
  ],
  "normalized_text": "Kesarpani mein handpump se paani nahi aa raha hai. Team ke paas spare part hi nahi tha. Phone [PHONE].",
  "phonetic_key": "ksrpn mn hndpmp s pn nh rh h tm k ps spr prt h nh th phn [PHONE]",
  "category": "public_health_engineering/handpump/no_water",
  "confidence": 0.9999999999854439,
  "cause_evidence": [
    {
      "cause_code": "PARTS_MATERIAL_SHORTAGE",
      "spans": [
        {
          "source": "complaint",
          "start": 64,
          "end": 86,
          "text": "spare part hi nahi tha",
          "match_type": "lexicon"
        }
      ],
      "prototype_similarity": 0.3957805931568146
    }
  ],
  "suggested_link": null,
  "history_status": "location_required"
}
```

## POST /recommendations/HS-handpump-GWALIOR-01--PARTS_COUNT/decision

Records an acceptance, modification, or rejection in SQLite. Use the recommendation ID returned by the case file. A rejection requires `reason`. Use `modification` to describe a changed intervention. Decision text is redacted before it is stored.

Request JSON

```json
{
  "decision": "reject",
  "reason": "Check depot stock records before confirming the action."
}
```

Response JSON

```json
{
  "id": 1,
  "timestamp": "2026-12-01T06:54:09.047Z",
  "event": "recommendation.decision",
  "recommendation_id": "HS-handpump-GWALIOR-01--PARTS_COUNT",
  "decision": "reject",
  "reason": "Check depot stock records before confirming the action.",
  "modification": null
}
```

## GET /activity?limit=1

Returns the newest recorded decision first. Use `offset` to advance the page.

Response JSON

```json
{
  "items": [
    {
      "id": 1,
      "timestamp": "2026-12-01T06:54:09.047Z",
      "event": "recommendation.decision",
      "recommendation_id": "HS-handpump-GWALIOR-01--PARTS_COUNT",
      "decision": "reject",
      "reason": "Check depot stock records before confirming the action.",
      "modification": null
    }
  ],
  "total": 1
}
```
