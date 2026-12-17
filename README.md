# P³-KT

**Continual Knowledge Tracing through Population and Personal State Updates**

This repository provides the Python implementation of P³-KT, its six ablations and the main evaluation scripts. It links to the nine original datasets below. Obtain the data from each provider and follow its access, use and citation terms. Student records, trained models and experimental outputs stay outside this repository.

[Data sources](#find-the-original-datasets) · [Quick start](#quick-start) · [Input format](#input-format) · [Experiments](#experiments)

## Find the original datasets

| Dataset | Source and release | Access |
|:---|:---|:---|
| ASSIST12 | [ASSISTments](https://sites.google.com/site/assistmentsdata/datasets/2012-13-school-data-with-affect) · 2012–13 school year with affect predictions | Use the full release in the data section. The small example contains only the first few rows. |
| ASSIST17 | [ASSISTments](https://sites.google.com/view/assistmentsdatamining/dataset) · 2017 Data Mining Competition | Register on the competition page to receive the access link by email. |
| Junyi15 | [Junyi Academy via DataShop](https://pslcdatashop.web.cmu.edu/DatasetInfo?datasetId=1198) · Math Practicing Log through January 2015 (ID 1198) | Open the Files tab for the practice log. Follow DataShop access instructions. |
| Algebra05 | [KDD Cup 2010](https://www.kdd.org/kdd-cup/view/kdd-cup-2010-student-performance-evaluation/Data) · Algebra I 2005–2006 | Development data • `algebra_2005_2006.zip` |
| Bridge06 | [KDD Cup 2010](https://www.kdd.org/kdd-cup/view/kdd-cup-2010-student-performance-evaluation/Data) · Bridge to Algebra 2006–2007 | Development data • `bridge_to_algebra_2006_2007.zip` |
| EdNet-KT2 | [Riiid](https://github.com/riiid/ednet#kt2) · EdNet, KT2 level | Use the KT2 event log. The appendix abbreviates this dataset to EdNet. |
| Bridge08 | [KDD Cup 2010](https://www.kdd.org/kdd-cup/view/kdd-cup-2010-student-performance-evaluation/Data) · Bridge to Algebra 2008–2009 | Challenge data • `bridge_to_algebra_2008_2009.zip` |
| EDM23 | [International Educational Data Mining Society](https://educationaldatamining.org/edm2023/edm-cup-2023/) · EDM Cup 2023 | Follow the Kaggle competition link for the in-unit practice data. |
| Slep15 | [Masaryk University](https://www.fi.muni.cz/adaptivelearning/data/slepemapy/) · Adaptive geography practice through 21 May 2015 | Select `2015-05-21.zip` for the full 2015 release. |

The three KDD Cup entries share a download page. Match the course and academic year to the archive name. [Carnegie Mellon DataShop](https://pslcdatashop.web.cmu.edu/KDDCup/downloads.jsp) also hosts the challenge. For Junyi15, the [files page](https://pslcdatashop.web.cmu.edu/Files?datasetId=1198) belongs to the same record as the dataset description.

## Quick start

Use Python 3.10 or later. In an activated virtual environment, run the following commands from the repository root.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
```

The tests generate temporary synthetic interactions. They check the sparse update against a dense solve, the effect of changing future labels, neutral predictions on unseen knowledge components (KCs), bootstrap weights, and the experiment drivers. They require no downloads beyond the Python dependencies.

## Input format

Prepare a separate UTF-8 CSV for each dataset. Follow the provider's schema to identify responses and exercise IDs. Use the following header.

```text
cohort,learner,kc,item,correct,start,end
```

| Field | Meaning |
|:---|:---|
| `cohort` | `history` for initialization records or `evaluation` for the forecast cohort. A learner belongs to one cohort. |
| `learner` | Local pseudonymous learner identifier. |
| `kc`, `item` | Nonempty, stable identifiers for the knowledge component and exercise. |
| `correct` | Binary response, 1 for correct and 0 for incorrect. |
| `start`, `end` | Numeric Unix timestamps in seconds for the start of the attempt and the availability of its outcome. Use the same time base for the split. |

Supply rows in the intended practice order within each learner. Keep only valid interactions. For the algebra courses, use the combination of problem and step names as the exercise. For Junyi15, use the exercise as the KC and the exercise–problem-type pair as the item. For Slep15, use the queried place as the KC and pair it with the question type for the item. EdNet-KT2 and EDM23 event streams require response extraction before conversion.

The loader retains the first 100 rows per learner. Evaluation learners need 100 responses. History learners may have shorter sequences. Every retained history outcome must precede the split. Choose the historical pool, evaluation cohort and time split before running the experiment. The scripts accept normalized input and do not include provider-specific raw file parsers, original learner assignments or third-party baseline implementations.

## Experiments

### Time-based evaluation and ablations

Set `SPLIT_SECONDS` in your shell to the chosen split timestamp. Use a fresh output path for each prepared panel. The following shell commands illustrate the workflow.

```sh
python prepare.py responses.csv panel.npz --split "$SPLIT_SECONDS"
python evaluate.py panel.npz --days 1 --draws 2000
python analysis.py panel.npz --cadence
```

The panel contains response sequences. Keep it private. The two evaluation commands print aggregate JSON to standard output. Each eligible prefix from 11 to 90 produces ten predictions. Exercises and KCs are known at the forecast origin. All ten outcomes must still be unobserved. The population receives newly available responses at interval boundaries. Personal inference uses only the observed prefix.

- [population.py](population.py) implements penalized Rasch initialization and the sparse precision update using linearized [Bayesian Online Natural Gradient](https://doi.org/10.52202/079017-4167).
- [snapshots.py](snapshots.py) selects the shared state available for each forecast. [core.py](core.py) estimates ability, filters local KC states and computes multi-step probabilities.
- [evaluate.py](evaluate.py) evaluates P³-KT and the six variants from Section 5.3. These freeze the population, remove local inference, do both, remove state transitions, use logit emissions or carry forward the old posterior.
- [bootstrap.py](bootstrap.py) resamples learners with all their windows together. AUC excludes single-class bootstrap draws. The report gives the valid draw count. Accuracy uses a strict probability threshold of 0.5.
- [analysis.py](analysis.py) reports gains by forecast position and NLL reductions by prior KC exposure. Use `--cadence` to compare population update times and NLL at one, three and seven days. Only the update routine is timed. Use `--gamma` to evaluate a logit amplitude chosen on separate historical validation data.

### Synchronized prefix and cohort-size experiments

[prefix.py](prefix.py) uses the evaluation pool in a prepared panel and advances all sampled learners together. The first ten responses initialize the model. Each subsequent step reveals one additional response per learner before the next ten predictions. These experiments use a response count clock independent of calendar time.

```sh
python prefix.py panel.npz --sizes 100 --end 90 --repeats 5 --seed 0
python prefix.py panel.npz --sizes 100 200 300 400 500 1000 --end 10 --repeats 5 --seed 0
```

Each requested size must fit the supplied pool. The second command requires a separate pool with at least 1,000 eligible learners. The same random ordering supplies the nested samples in a draw. The seed above is an example. Exact numerical comparisons depend on input preprocessing, cohort selection, split times and sampling seeds.
