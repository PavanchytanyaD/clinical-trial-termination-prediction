# Agent evaluation

Data version 20261115, writer and judge `claude-opus-5-5`, prompt `writer-v3+review-v1`. 8 test-split trials (6 stopped, 2 completed), 1 declined (12.5%), 0 errors.

| Metric | Result | Target | Met | Notes |
|---|---|---|---|---|
| Citation validity (code) | 100.0% | 98% | yes | 61 citations in 7 reports; first writer attempt 100.0% |
| Grounding (Claude judge) | 100.0% | 90% | yes | report-level, 7 reports; claim-level 100.0% |
| Reason match (Claude judge) | 80.0% | 70% | yes | any of the top 3 reasons, 5 stopped trials; top-1 40.0% |

Theme-level check in code (predicted themes vs the themes of the recorded reason, same keyword rules as the agent):

- agent: top 3 80.0%, top 1 40.0%
- baseline that always predicts the most common themes (Enrollment or recruitment, COVID-19 disruption, Investigator, site or regulatory issues): top 3 60.0%, top 1 40.0%
- reason match counting declined stopped trials as misses: 66.7%

Gold reasons by theme: {'Sponsor or business decision': 2, 'Enrollment or recruitment': 2, 'Investigator, site or regulatory issues': 2}

## Per trial

| NCT id | Kind | Risk | Declined | Citations valid | Grounded | Match | Recorded reason | Predicted |
|---|---|---|---|---|---|---|---|---|
| NCT04192019 | stopped | 37% |  | 10/10 | yes | no | Prioritization of other projects | COVID-19 disruption, Enrollment or recruitment, Funding |
| NCT04195958 | stopped | 30% |  | 6/6 | yes | yes | Due to low enrollment, this study was terminated early. | Sponsor or business decision, Enrollment or recruitment, COVID-19 disruption |
| NCT04176913 | stopped | 37% |  | 9/9 | yes | yes | Both the sponsors and collaborator are considering terminating the study | Sponsor or business decision, Other, Enrollment or recruitment |
| NCT04149821 | stopped | 51% |  | 9/9 | yes | yes | Terminated due to low accrual | Enrollment or recruitment, Funding, Investigator, site or regulatory issues |
| NCT04197102 | stopped | 16% |  | 11/11 | yes | yes | Suspended (The UT IRB determined that CBD oil is being used as a drug as defined by the FD | COVID-19 disruption, Enrollment or recruitment, Investigator, site or regulatory issues |
| NCT04175054 | stopped | 64% | yes | / |  |  | Study no longer feasible. |  |
| NCT04205097 | completed | 16% |  | 9/9 | yes |  |  | Other, Enrollment or recruitment, COVID-19 disruption |
| NCT04142983 | completed | 44% |  | 7/7 | yes |  |  | COVID-19 disruption, Enrollment or recruitment, Investigator, site or regulatory issues |
