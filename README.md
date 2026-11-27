# Hidden Unfairness in Clinical Risk Models

I audited two clinical risk models for groups of patients they under-serve, using the subgroup method from Kearns, Neel, Roth and Wu (2018). A model can look fair when you check sex, race and age one at a time and still treat a combination of them, such as young Hispanic women or older White men, quite differently. The paper calls this fairness gerrymandering, and what I wanted to know was whether that lens finds problems in clinical risk scores that a standard fairness check would miss. I replicated it on the paper's own dataset, applied it to hospital readmission and high healthcare use, tried the paper's fix, and turned the audit into a tool that a hospital quality team could run on its own risk scores.

This is research code on public data, not a validated clinical tool. Every number below comes from `results/*.json` and is measured on held-out test patients.

![Share of high-need MEPS patients flagged, by subgroup](figures/meps_need_missed.png)

## What I found

The result I care most about is who counts as high-need. The MEPS model predicts how much care someone will use, which is a stand-in for how ill they are. Among adults with three or more chronic conditions, flagging the top 20% by risk reaches 70% of White patients but 61% of Black patients and 56% of Hispanic patients. That points the same way as the proxy-label bias Obermeyer et al. (2019) found in a widely used care-management algorithm. Part of the gap may come from age differences between the groups, which I haven't adjusted for.

For missed patients, age matters most. When a programme flags the top 20%, both models miss young patients far more often than older ones. Adults aged 18 to 29 who become high users in MEPS are missed 43.8 points more often than average, and patients under 40 in the readmission data are missed 24.1 points more often. A plain check by age would find this, and here the worst intersection is only 1.1 to 1.2 times the worst single attribute.

The intersections show up in calibration, which matters because calibration is what a clinician relies on when reading a risk score as a patient's actual risk. On MEPS no single attribute is off by more than 3.8 points, but for White men aged 65 and over the model under-states the chance of high use by 11.8 points, 3.1 times the worst single-attribute gap.

The paper's fair-training algorithm removes about two-thirds of the worst miss-rate disparity, at a cost of 0.5 to 2.6 points of balanced accuracy. On these clinical datasets training for single attributes did as well as training for subgroups, because the main disparity is age, which is itself a single attribute. So on these datasets I think the subgroup search is more useful for auditing a model than for training one.

On the paper's own dataset, Communities and Crime, the effect replicates clearly: the worst intersection is 2.5 to 3.5 times the worst single attribute. I also found what looks like an indexing bug in the authors' reference code. When I reproduce it in my port, training error jumps from 17.0% to 67.9%. I still need to confirm it with the original package before reporting it.

![Calibration gaps on MEPS for single attributes and their combinations](figures/meps_calibration.png)

## Data

I used two clinical datasets. MEPS 2015 has 25,577 adults, and the outcome is ten or more visits or nights of care in the year. Diabetes 130-US has 69,970 hospital patients, and the outcome is readmission within 30 days. For MEPS I also measure need separately, as a count of 13 diagnosed chronic conditions. Communities and Crime (the paper's dataset) checks the replication, and Adult income is a further check in an appendix.

Both clinical models are race-blind: race is never an input and I use it only for the audit. I keep one encounter per patient in the diabetes data so nobody is in both train and test, and I use one stratified 70/30 split.

## How it works

For each group I compute its gap, the group's rate minus the overall rate, with a 95% interval. I also compute the paper's size-weighted version, which multiplies the gap by the group's share of patients. I audit the same risk score in three ways: who is missed when the top 20% are flagged, whether predicted risk matches observed risk in each group, and, on MEPS, who is missed when the label is chronic illness instead of care use. The search covers every value of each attribute and every combination of up to three, such as female, Hispanic and aged 18 to 29.

The fix is the paper's fictitious-play algorithm. A learner trains a weighted classifier, an auditor finds the subgroup with the largest weighted disparity and raises its weight, and they repeat. The final model averages the learner's models.

The full method, every result table and the replication details are in [METHOD.md](METHOD.md).

## The audit tool

A clinical quality or equity team uploads de-identified predictions, sets the programme's capacity and picks a measure (missed patients, false alarms or calibration). The tool returns a report, on screen or as a PDF, listing the worst single attributes and combinations. It only flags a difference that survives Benjamini–Hochberg correction for multiple comparisons. It runs on FastAPI with a React front end, and Docker packages both.

An LLM writes a short plain-English summary from the computed figures, never from patient rows. A checker matches every number in that summary against the results and against the group it belongs to. If anything fails, the tool shows a fixed template instead.

I tested the tool on simulated patients with a known bias planted in a known subgroup. It found gerrymandered bias 92 to 100% of the time, while checking one attribute at a time caught it 4% of the time. On fair data it raised a false alarm 2 to 6% of the time with the correction, against 72 to 76% without it. The checker caught every case where I attached a correct number to the wrong group.

![The audit report in the web app](docs/screenshot_full.png)

## Limitations

None of this is clinically validated. The audit shows where to look, but it doesn't establish that any group gets worse care. Care use and readmission are proxies for need, and my need measure counts self-reported diagnoses, so groups with less access to diagnosis will look healthier than they are. I didn't use MEPS survey weights, so rates describe the sample rather than the US population, and everything rests on one split and one seed.

Searching hundreds of subgroups favours noisy small ones. The tool controls the false discovery rate, but the lists of largest gaps still need reading alongside their intervals. Size-weighting is a value judgement too: it tolerates large gaps in small groups, which is why the tool also shows raw gaps. I studied the reference-code issue through my own port, not the original package.

## Running the code

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
bash scripts/download_data.sh          # UCI datasets + MEPS 2015 (~40 MB)
python scripts/run_experiments.py      # ~15 min on a laptop; writes results/ and figures/
python evals/audit_detection.py        # detection eval (~3 min, no API key)
pytest -q

# The audit tool: API and web app together on :8000
cd frontend && npm install && npm run build && cd ..
uvicorn app.api:app --port 8000        # or: docker compose up --build
```

The LLM summaries need `OPENROUTER_API_KEY` (free models) or `ANTHROPIC_API_KEY`; without a key the tool uses the template. [METHOD.md](METHOD.md) lists every script, the API endpoints and the full evaluation.

## References

- Kearns, M., Neel, S., Roth, A., Wu, Z. S. (2018). Preventing Fairness Gerrymandering: Auditing and Learning for Subgroup Fairness. *ICML*. arXiv:1711.05144.
- Obermeyer, Z., Powers, B., Vogeli, C., Mullainathan, S. (2019). Dissecting racial bias in an algorithm used to manage the health of populations. *Science* 366(6464).
- Strack, B. et al. (2014). Impact of HbA1c Measurement on Hospital Readmission Rates. *BioMed Research International*.
- Agency for Healthcare Research and Quality. Medical Expenditure Panel Survey, 2015 Full Year Consolidated Data File (HC-181).
- GerryFair reference implementation: https://github.com/algowatchpenn/GerryFair (MIT).

The full reference list is in [METHOD.md](METHOD.md#references).

## Licence

MIT. Datasets are from the UCI Machine Learning Repository and AHRQ (MEPS public use files) under their respective terms.
