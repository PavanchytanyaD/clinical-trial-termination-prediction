# Agent evaluation

Data version 20261115, writer and judge `claude-opus-5-5`, prompt `writer-v3+review-v1`. 50 test-split trials (40 stopped, 10 completed), 4 declined (8.0%), 0 errors.

| Metric | Result (95% interval) | Target | Met | Notes |
|---|---|---|---|---|
| Citation validity (code) | 100.0% (99% to 100%) | 98% | yes | 393 citations in 46 reports; first writer attempt 100.0% |
| Grounding (Claude judge) | 100.0% (92% to 100%) | 90% | yes | report-level, 46 reports; claim-level 100.0% |
| Reason match (Claude judge) | 70.3% (54% to 82%) | 70% | yes | any of the top 3 reasons, 37 stopped trials; top-1 35.1%; strict judge `match-v2-strict` (first, more lenient judge prompt: 81.1%) |

Theme-level check in code (predicted themes vs the themes of the recorded reason, same keyword rules as the agent):

- agent: top 3 64.9%, top 1 29.7%
- baseline that always predicts the most common themes (Enrollment or recruitment, COVID-19 disruption, Investigator, site or regulatory issues): top 3 70.3%, top 1 35.1%

The same theme check without Claude on all 622 stopped test trials with a recorded reason (top themes of the similar past stopped trials, which is the ranking the writer gets):

- retrieval: top 3 73.5% (70% to 77%), top 1 40.8%
- most common themes baseline: top 3 59.2% (55% to 63%), top 1 29.1%

- reason match counting declined stopped trials as misses: 65.0%

Gold reasons by theme: {'Enrollment or recruitment': 14, 'Investigator, site or regulatory issues': 10, 'Funding': 7, 'COVID-19 disruption': 6, 'Other': 6, 'Efficacy or futility': 2, 'Safety': 2, 'Sponsor or business decision': 1}

## Per trial

| NCT id | Kind | Risk | Declined | Citations valid | Grounded | Match | Recorded reason | Predicted |
|---|---|---|---|---|---|---|---|---|
| NCT04174911 | stopped | 16% |  | 9/9 | yes | yes | covid 19 | Sponsor or business decision, Enrollment or recruitment, COVID-19 disruption |
| NCT04186377 | stopped | 27% |  | 8/8 | yes | yes | Inability to recruit subjects | Enrollment or recruitment, COVID-19 disruption, Investigator, site or regulatory issues |
| NCT04173325 | stopped | 64% |  | 6/6 | yes | no | Closed by the IRB 5/26/22 due to non-compliance | Enrollment or recruitment, Sponsor or business decision, Funding |
| NCT04153071 | stopped | 31% |  | 10/10 | yes | no | Per Investigator and sponsor decision | Enrollment or recruitment, Investigator, site or regulatory issues, COVID-19 disruption |
| NCT04169360 | stopped | 47% |  | 8/8 | yes | yes | The FDA determined that there is not adequate safety information to continue clinical inve | COVID-19 disruption, Safety, Sponsor or business decision |
| NCT04197219 | stopped | 77% |  | 9/9 | yes | no | PI is leaving institution | Enrollment or recruitment, Other, Funding |
| NCT04154150 | stopped | 21% |  | 7/7 | yes | no | Midway through this pilot study, funding was obtained to support a much larger study of th | COVID-19 disruption, Enrollment or recruitment, Investigator, site or regulatory issues |
| NCT04150666 | stopped | 12% |  | 8/8 | yes | yes | No subjects are willing to participating. | Enrollment or recruitment, COVID-19 disruption, Investigator, site or regulatory issues |
| NCT04180761 | stopped | 37% |  | 8/8 | yes | yes | No partecipants Enrolled | Enrollment or recruitment, Investigator, site or regulatory issues, Funding |
| NCT04209790 | stopped | 77% |  | 10/10 | yes | yes | Suspended to identify a permanent PI at site level. Decision to Terminate was made on 7/29 | Enrollment or recruitment, Investigator, site or regulatory issues, Funding |
| NCT04720742 | stopped | 37% |  | 11/11 | yes | yes | Due to the COVID-19 pandemic the financial sponsor of the trial suspended the study fundin | Enrollment or recruitment, Funding, Investigator, site or regulatory issues |
| NCT04199754 | stopped | 64% |  | 9/9 | yes | yes | Slow accrual rate due to national contrast shortage | Enrollment or recruitment, Investigator, site or regulatory issues, Funding |
| NCT04140513 | stopped | 37% |  | 7/7 | yes | yes | PI decision | Enrollment or recruitment, Investigator, site or regulatory issues, Funding |
| NCT04131556 | stopped | 9% |  | 9/9 | yes | yes | The study was stopped because based on the planned interim analysis of the data of Part 1, | Sponsor or business decision, Other, Investigator, site or regulatory issues |
| NCT04154033 | stopped | 21% | yes | / |  |  | Funding |  |
| NCT04129320 | stopped | 44% |  | 8/8 | yes | yes | Change in study design | Sponsor or business decision, Enrollment or recruitment, COVID-19 disruption |
| NCT04182945 | stopped | 16% |  | 8/8 | yes | yes | Not enough patients having fever symptoms | Enrollment or recruitment, COVID-19 disruption, Investigator, site or regulatory issues |
| NCT04149522 | stopped | 44% |  | 10/10 | yes | no | The mepitel film was expired and was no longer available. | Enrollment or recruitment, Investigator, site or regulatory issues, COVID-19 disruption |
| NCT04201145 | stopped | 51% |  | 11/11 | yes | no | Funding complications coupled with competing scientific objectives | Enrollment or recruitment, Sponsor or business decision, Safety |
| NCT04145674 | stopped | 51% |  | 8/8 | yes | no | budget issues | Sponsor or business decision, COVID-19 disruption, Enrollment or recruitment |
| NCT04227327 | stopped | 44% |  | 10/10 | yes | yes | Difficulties in patient recruitment | Enrollment or recruitment, Sponsor or business decision, Other |
| NCT04166929 | stopped | 64% |  | 8/8 | yes | yes | low recruitment | Enrollment or recruitment, Funding, COVID-19 disruption |
| NCT04197362 | stopped | 27% |  | 8/8 | yes | yes | The study was terminated due to the PI leaving for sabbatical. | COVID-19 disruption, Investigator, site or regulatory issues, Enrollment or recruitment |
| NCT04199520 | stopped | 44% |  | 7/7 | yes | yes | In clinical treatment, most patients with stage IV breast cancer received surgical treatme | Enrollment or recruitment, Investigator, site or regulatory issues, Funding |
| NCT04181957 | stopped | 9% |  | 8/8 | yes | yes | COVID-19 | COVID-19 disruption, Enrollment or recruitment, Funding |
| NCT04163679 | stopped | 9% | yes | / |  |  | Enrollment issues |  |
| NCT04165148 | stopped | 21% |  | 9/9 | yes | no | There is no more material | Enrollment or recruitment, COVID-19 disruption, Investigator, site or regulatory issues |
| NCT04163718 | stopped | 37% |  | 9/9 | yes | no | Drug no longer available | Sponsor or business decision, Enrollment or recruitment, Funding |
| NCT04197999 | stopped | 44% |  | 9/9 | yes | yes | After demonstrating the on target effect of GMI-1359 via pharmacodynamic markers (CXCR4 an | Sponsor or business decision, Other, Enrollment or recruitment |
| NCT04165408 | stopped | 16% |  | 9/9 | yes | yes | One site still open but on hold due to financial issues. Enrollment will resume once payme | Enrollment or recruitment, Investigator, site or regulatory issues, Funding |
| NCT04206761 | stopped | 37% |  | 7/7 | yes | yes | issues related to Covid-19 restrictions/shutdowns | Enrollment or recruitment, Investigator, site or regulatory issues, COVID-19 disruption |
| NCT04216472 | stopped | 63% |  | 8/8 | yes | yes | \<75% participation | Enrollment or recruitment, Funding, Other |
| NCT04207320 | stopped | 37% |  | 8/8 | yes | yes | Study terminated by PI | Enrollment or recruitment, Other, Funding |
| NCT04178564 | stopped | 27% |  | 9/9 | yes | yes | Covid-19 pandemic | Investigator, site or regulatory issues, COVID-19 disruption, Enrollment or recruitment |
| NCT04175132 | stopped | 16% |  | 9/9 | yes | no | New efficacy data from another study | Other, Sponsor or business decision, Enrollment or recruitment |
| NCT04232852 | stopped | 9% |  | 8/8 | yes | no | lack of funding | Enrollment or recruitment, COVID-19 disruption, Investigator, site or regulatory issues |
| NCT04182867 | stopped | 20% |  | 11/11 | yes | yes | Participant recruitment difficulties within the time frame | COVID-19 disruption, Enrollment or recruitment, Investigator, site or regulatory issues |
| NCT04202211 | stopped | 100% | yes | / |  |  | Protocol changed substantially enough to warrant a separate submission |  |
| NCT04176419 | stopped | 44% |  | 7/7 | yes | yes | Workforce shortage | Investigator, site or regulatory issues, Enrollment or recruitment, Funding |
| NCT04178642 | stopped | 44% |  | 8/8 | yes | yes | no participants enrolled | Enrollment or recruitment, Investigator, site or regulatory issues, Funding |
| NCT04195828 | completed | 20% |  | 7/7 | yes |  |  | Enrollment or recruitment, Other, Funding |
| NCT04201353 | completed | 16% |  | 8/8 | yes |  |  | COVID-19 disruption, Enrollment or recruitment, Investigator, site or regulatory issues |
| NCT04195321 | completed | 21% |  | 10/10 | yes |  |  | Enrollment or recruitment, COVID-19 disruption, Investigator, site or regulatory issues |
| NCT04191876 | completed | 16% |  | 9/9 | yes |  |  | COVID-19 disruption, Enrollment or recruitment, Investigator, site or regulatory issues |
| NCT04152668 | completed | 44% | yes | / |  |  |  |  |
| NCT04161989 | completed | 21% |  | 9/9 | yes |  |  | Enrollment or recruitment, COVID-19 disruption, Investigator, site or regulatory issues |
| NCT04144426 | completed | 2% |  | 10/10 | yes |  |  | COVID-19 disruption, Enrollment or recruitment, Funding |
| NCT04183140 | completed | 27% |  | 9/9 | yes |  |  | Enrollment or recruitment, COVID-19 disruption, Investigator, site or regulatory issues |
| NCT04163406 | completed | 9% |  | 8/8 | yes |  |  | COVID-19 disruption, Enrollment or recruitment, Funding |
| NCT04210440 | completed | 6% |  | 7/7 | yes |  |  | Other, Investigator, site or regulatory issues, Enrollment or recruitment |
