# DecisionLift

[Live leaderboard](https://huggingface.co/spaces/AndreasG2001/DecisionLift) · [Study](study/README.md) · [Results](results/decisionlift-v1/summaries/) · [Reproduce](guides/reproducing.md) · [Contribute](CONTRIBUTING.md)

**What can a decision model tell us about the text in a table, and when does its answer help a tabular predictor?** A decision model reads a question and assigns probabilities to a fixed set of answers. Asking about the target gives the model a focus without fitting it to labelled examples from the table.

DecisionLift is an open evaluation framework. It saves the probabilities once and uses them in two ways.

- **[Model behaviour](notebooks/A/A_synthesis.ipynb)** examines what the model can distinguish from text alone, how well its confidence reflects accuracy, and whether it responds differently to a change in wording and a change in meaning.
- **[Predictive value](notebooks/general/4_synthesis.ipynb)** measures what the same probabilities add as features. Keep the predictor and held-out rows fixed. Change what the predictor already knows about the text.

## What we found

The first study compares 16 open-weight decision models and four tabular predictors on 18 of MulTaBench’s 20 core text datasets. **The same answers add less when the predictor already has a text representation.** The average gain on each dataset was highest with structured inputs alone, smaller with frozen E5 and smallest with fine-tuned E5. Individual models and predictors vary.

| Starting inputs, always including structured columns and text availability | Change in AUC with answers, 9 classification tasks | Change in R² with answers, 9 regression tasks |
| --- | ---: | ---: |
| No representation of text content | +0.1322 | +0.3002 |
| Frozen E5-small | +0.0174 | +0.0542 |
| Fine-tuned E5-small | +0.0059 | +0.0403 |

For each dataset and predictor we take the median five-fold score across the 16 models, subtract the matched reference, then average equally over predictors and datasets. Classification uses binary or macro one-vs-rest ROC AUC. The median describes the panel. Using the mean instead gives the same ordering on 17 of 18 datasets. Holding the decision model fixed, the gain fell at both steps in [1,023 of 1,152 comparisons](notebooks/general/5_framework_results.ipynb). The comparisons share datasets and folds. Scores for each model appear separately in the [explorer](https://huggingface.co/spaces/AndreasG2001/DecisionLift). [See the paired results and planned tests](notebooks/general/4_synthesis.ipynb).

Replacing fine-tuned E5 with the answers lowered the average score on 12 of 18 datasets, while adding the answers alongside it raised the average on all 18. On four datasets that increase was 0.001 or less.

The additions above the two embeddings are **descriptive**. The twelve planned comparisons tested answers against structured inputs and as a replacement for each embedding, separately for each predictor. Under the [amended gap rule](results/README.md#predictive-comparisons), only the four comparisons with structured inputs passed the joint Holm correction.

[MulTaBench](https://arxiv.org/abs/2605.10616v3) selected datasets where text improved predictions alongside structured columns and supervised adaptation helped further. We excluded Zomato for its text volume and Spotify for its 114 answer classes before comparing model scores. Some fields contain formatted numbers or strong clues to the target. The study measures how usefully each representation exposes that information on these tasks. A gain alone cannot tell us whether the embedding lacked the information. For Product Sentiment, a [class-name mismatch](results/README.md#product-sentiment) affects the interpretation of direct scores. We retain the published data and report comparisons with and without that table.

## Install or explore

The [public explorer](https://huggingface.co/spaces/AndreasG2001/DecisionLift) includes downloadable tables. To reproduce it offline, run these commands from a checkout with Python 3.12. This version is available from source.

```bash
python -m pip install .
python -m decisionlift list
python -m decisionlift verify --suite decisionlift-v1 --records-only
python -m decisionlift report --suite decisionlift-v1 --site output/site
```

Open `output/site/index.html`. The check validates the published records and inventory. Recomputing scores requires the [underlying evidence](results/README.md#checking-the-original-evidence) and the evaluation dependencies (`python -m pip install ".[evaluation]"`). Use the [locked study environment](documentation/README.md) for development and [notebook execution](documentation/README.md#run-the-notebooks).

## Available evidence

| Question | Where to look |
| --- | --- |
| Do answers track outcomes, follow meaning and reflect text similarity? | [Outcome alignment](notebooks/A/A1.ipynb) · [Interventions](notebooks/A/A2.ipynb) · [Similarity](notebooks/A/A3.ipynb) |
| What changes when the predictor already sees text? | [Structured baseline](notebooks/B/B1.ipynb) · [Frozen embeddings](notebooks/B/B2.ipynb) · [Supervised representations](notebooks/B/B3.ipynb) · [Native text systems](notebooks/B/B4.ipynb) |
| What if labels or calls are scarce? | [Learning curves](notebooks/B/B5.ipynb) · [Where to ask](notebooks/B/B6.ipynb) |
| Which results are comparable? | [Study audit](notebooks/general/3_study_audit.ipynb) · [Coverage and replay limits](results/README.md#what-the-first-edition-covers) |
| How can I reuse the data? | [Load the pinned tables](guides/reproducing.md) · [Reuse a feature block](results/README.md#reuse-a-feature-block) · [Download options](results/README.md#choose-the-smallest-download) |

The [source tables](https://huggingface.co/collections/multabench/multabench-6ad47e4de18e12fe3931a551), [fold assignments](decisionlift/suites/partitions/decisionlift-v1.parquet), [scores](results/decisionlift-v1/) and [feature inventory](results/decisionlift-v1/response-index.json) are separate resources. The full prepared tables and row-level feature files in our research archive require access. The public explorer works without them.

## Framework and study

The [Python package](decisionlift/README.md) provides component interfaces, evaluations, versioned suites and result readers. The [study](study/README.md) fixes a model panel and comparisons in [configuration](config/structure.yaml). The [deployment interface](decisionlift/platform/README.md) keeps the study's [cluster adapter](deployments/adapters/vsc/) outside the package.

To add a model, start with `decisionlift init-model my_decider --access open_weight` or `--access api`. See [open-weight adapters](extensions/decision_models/README.md), [hosted adapters](extensions/hosted_models/README.md) and [contribution checks](CONTRIBUTING.md). Registration makes a model available for planning. Only reviewed measurements enter a release.

## Sources and citation

[Typed Decision Models on Tabular Data](https://arxiv.org/abs/2610.19536) evaluates decisions on table rows. [tab-jev](https://github.com/edamame-labs/tab-jev) uses decision outputs as features. DecisionLift pairs behavioural tests with controlled comparisons of what these answers add to different text representations. Cite the software using [CITATION.cff](CITATION.cff).

## Licence

The [MIT licence](LICENSE) covers DecisionLift code. Each dataset retains its original terms, linked in the [source register](decisionlift/suites/redistribution/decisionlift-v1.json). Weights and vendored code remain under their respective licences.

DecisionLift follows the [research project template](https://github.com/andreasgoethals/0.-Template).
