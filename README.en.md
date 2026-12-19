# Which of two posts by the same author gets more likes?

[日本語](README.md) · [Offline demo](web/index.html) · [Methods and reproduction guide](docs/methods.en.md) · [Holdout results](reports/holdout.json) · [Ranking results](reports/ranking.json)

PostRank compares two drafts for the same account. The browser app shows which features favor each draft. The Python experiments use 1,258 Japanese posts on X to test how well different models can identify the post with more likes.

![Offline comparison of two Japanese drafts with a breakdown of the features that favor each one.](docs/preview.png)

## Compare two drafts offline

1. Download or clone the repository, keep the `web` folder intact and open [web/index.html](web/index.html) locally in a browser. No Python, server or API key is needed.
2. Select **EN** to switch the interface from Japanese to English. Enter two Japanese drafts for the same account. The result updates as you type.
3. Try adding a line break or a question mark. Inspect how each feature contributes to the score difference. To try the second model, turn on manual ratings and score each draft on eight dimensions from 1 to 10.

The app uses a linear model trained on 368 text-only posts. It measures **14 style features** directly in your browser, without an LLM or embeddings. The score difference tells you which draft the model favors. It cannot tell you the expected number of likes or the probability of winning.

On historical text-only pairs, the style model ranked **85/141** correctly (60.28%). The second model ranked **87/141** correctly (61.70%) using saved LLM ratings. **Manual ratings have not been validated.** See [the worked example with a cat](docs/methods.en.md#worked-example-with-a-cat).

## Do eight LLM ratings help on unseen authors?

On 237 pairs of Japanese posts on X, Ridge regression scored **56.54% with the ratings** and **53.59% without them**. The difference was **+2.95 percentage points**. The 95% bootstrap interval ran from −2.32 to +8.23 points, so the evidence for an improvement was inconclusive.

![Difference in paired accuracy after adding LLM ratings. The initial estimate of +8.86 percentage points fell to +2.95 points on new authors, where the interval includes zero.](reports/result.svg)

If a popular account posts about a cat and gets thousands of likes, what did the model pick up on? The topic, the writing, or the account's existing audience?

To reduce the influence of author popularity, the evaluation gives each author one vote. Two Ridge models predict like counts from the same text and image embeddings, posting conditions and author history. One also uses eight ratings of the writing, including surprise, relatability and the strength of the punchline. Both models are fitted from scratch. The test asks which post each model ranks higher.

| Stage | Posts | Scored pairs | With ratings | Without ratings | Difference |
|---|---:|---:|---:|---:|---:|
| Discovery, five-fold cross-validation by author | 507 | 158 | 65.51% | 56.65% | +8.86 pp |
| **Replication on new authors** | **751** | **237** | **56.54%** | **53.59%** | **+2.95 pp** |

The replication trained on the original 507 posts and evaluated on 751 posts from 275 other authors. The LLM saw each post's text with author metadata and engagement counts withheld. Topics, images and exposure could differ within a pair, so this experiment cannot establish whether rewriting a post would change its like count.

**A useful failure case.** Of the 751 evaluation posts, 98 reached at least 1,000 likes. The highest prediction from the full Ridge model was 602. A model can get the order right and still miss the size of a hit.

## Does learning the order directly help?

The follow-up compared five models using all 1,562 features. Pairwise logistic regression and RankNet learned which of two posts received more likes. The other three models learned to predict log counts. To compare them on the same terms, this analysis ranked posts by their **unrounded scores**.

| Model | Accuracy on 237 pairs | Difference from Ridge | 95% paired interval for difference |
|---|---:|---:|---:|
| Ridge | 56.54% | Reference | — |
| Elastic Net | 62.45% | +5.91 pp | −0.42 to +12.24 pp |
| Pairwise logistic regression | 58.65% | +2.11 pp | −4.64 to +8.86 pp |
| Multilayer perceptron | 56.54% | 0.00 pp | −4.22 to +4.22 pp |
| RankNet | 55.70% | −0.84 pp | −8.44 to +6.75 pp |

Elastic Net had the highest observed accuracy. Every interval included zero. This was an exploratory comparison on the same authors used in the earlier replication. [Training details and caveats](docs/methods.en.md#learning-to-rank) · [日本語の追加実験](docs/ranking.md)

## Run the public checks

From the repository root, in a macOS or Linux shell, use Python 3.12 or 3.14. The core commands run offline on CPU after installation and require no API key.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m postrank audit
python -m postrank.ranking --audit
python -m postrank demo
python -m unittest discover -s tests -v
```

| Command | What it does |
|---|---|
| `python -m postrank audit` | Recalculates the paired accuracy differences, confidence intervals and exact tests from the published joint outcome tables. |
| `python -m postrank.ranking --audit` | Checks the five models' paired results against Ridge for all 237 pairs and the 141 text-only pairs. No PyTorch installation is needed for the audit. |
| `python -m postrank demo` | Builds 1,562 features per post, splits by author, fits models and scores them on 144 synthetic posts. The demo scores have no bearing on the real study. |
| `python -m postrank custom example.npz` | Runs the same evaluation on [your own feature matrix](docs/methods.en.md#use-your-own-data). Add `--extended` to compare five regression methods. |
| `python -m postrank study "$SNAPSHOT"` | Checks file hashes and row alignment before refitting the study models. Requires the private snapshot. |
| `python -m postrank.bundle OUT.html` | Packages the offline app and its fitted coefficients in one HTML file. |

Use `node --test tests/web.test.cjs` to check the browser scoring logic. To train all five models on synthetic data, including both PyTorch networks, install the optional dependencies and run the ranking demo.

```sh
python -m pip install -r requirements-rank.txt
python -m postrank.ranking
```

The public reports contain aggregate counts and metrics. The study's posts, author handles, identifiers, images, per-post ratings and embeddings stay private. You can independently check the paired statistics in the research reports. Verifying the original observations and refitting the exact models require the private inputs.

## Where to start in the code

1. [encoding.py](postrank/encoding.py) assembles one feature row from supplied vectors, ratings and information available at posting time.
2. [dataset.py](postrank/dataset.py) checks cohort separation and selects candidate pairs before consulting like counts.
3. [models.py](postrank/models.py) fits the scalers on training rows and retrains each model after removing a feature group.
4. [metrics.py](postrank/metrics.py) and [study.py](postrank/study.py) preserve the pairing between model outcomes. The [tests](tests) include a check that changing evaluation labels leaves predictions unchanged.
5. [learners.py](postrank/learners.py) builds author-balanced training pairs. [ranking.py](postrank/ranking.py) compares the five models on a common split.
6. [portable.py](postrank/portable.py) fits the browser models. [score.js](web/score.js) computes each feature's contribution locally.

## Research context and disclosure

[Tan, Lee and Pang (2014)](https://aclanthology.org/P14-1017/) compared tweets sharing both an author and a URL. This study holds the author fixed and asks whether ratings add predictive information for likes. See the [methods, related work and limitations](docs/methods.en.md) for the differences in design.

This independent seminar project used OpenAI Codex for implementation, documentation, text ratings and verification. The analysis uses saved ratings throughout. The exact LLM version and sampling settings were unavailable, so fresh ratings may differ.
