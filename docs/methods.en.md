# Measuring the value of LLM ratings for same-author post ranking

[English overview](../README.en.md) · [日本語](../README.md) · [Original protocol in Japanese](protocol.md) · [Aggregate reports](../reports)

| Question | Training inputs | Evaluation |
|---|---|---|
| [Do LLM ratings help?](#reconstruct-the-primary-comparison) | 507 posts, 1,562 or 1,554 columns | Rounded Ridge predictions on 237 pairs |
| [Does learning the order directly help?](#learning-to-rank) | 507 posts, all 1,562 columns | Unrounded scores on the same 237 pairs |
| [What can run offline in a browser?](#how-the-browser-compares-drafts) | 368 text-only posts, 14 or 22 columns | The 141 pairs in which both posts contained only text |

## Design and sampling

The initial analysis used five-fold cross-validation with authors kept intact. Among the comparisons examined, removing eight LLM ratings appeared to hurt same-author ranking. The replication asked one primary question. **Does adding those eight columns to Ridge regression increase paired accuracy on new authors?**

The [local protocol](protocol.md) fixed the comparison and decision rule after inspection of the discovery results and the new cohort's size, distribution and missingness, but before calculating replication performance. There was no external preregistration. The discovery estimate is subject to selection bias.

| Cohort | Authors | Posts | With images | Median age at observation | At least 1,000 likes |
|---|---:|---:|---:|---:|---:|
| Discovery and training | 178 | 507 | 139 | 47.36 hours | 29 (5.7%) |
| Replication | 275 | 751 | 179 | 49.19 hours | 98 (13.0%) |

Public timelines were observed through a mirror of X on December 17 and 18, 2026. The sampling frame favored authors who had previously appeared in a popularity ranking. The study used the first page of each timeline and excluded replies, reposts, quotes, pinned posts and posts containing links. Blank counts were treated as missing, which may underrepresent posts with few reactions.

For replication, 324 of 332 requested timelines yielded parseable pages. Of 3,367 candidates, 439 lacked required counts, 103 were too short and seven were duplicates. From the remaining 2,818 posts, the study kept up to three per author, aged 24–168 hours at observation and closest to 48 hours. All 751 selected posts had complete feature rows. The cohorts shared no authors, post IDs or normalized text. The split tests transfer to new authors. Publication dates overlapped, so performance on future posts remains an open question.

## From one post to 1,562 features

The [encoder](../postrank/encoding.py) accepts precomputed text and image vectors, eight integer scores and contextual inputs. The table uses zero-based Python slices with an exclusive upper bound.

| Columns | Input | Construction |
|---|---|---|
| `0:768` | Text | Frozen EmbeddingGemma 300M vector, normalized to unit length |
| `768:776` | Ratings | Surprise, relatability, originality, vividness, word choice, concision, punchline and willingness to share, each scored 1–10 |
| `776:781` | Posting time | Sine and cosine for time of day and weekday in Japan, plus a weekend flag |
| `781:784` | Attachments | Image flag, video flag and number of attachments capped at four. The evaluation used text and still images only. |
| `784:786` | Recent topics | Maximum normalized character trigram overlap with a separate panel over the preceding 24 hours, plus the fraction of panel posts with any overlap |
| `786:794` | Author history | For ordinary and previously ranked posts separately, record presence, sample size, log of one plus median likes and log of one plus median views |
| `794:1562` | Image | Unit vector from the first image using Apple Vision Feature Print Revision 2, or zeros for a text-only post |

The LLM scored each post individually in randomized order. It received a temporary key and text with URLs and account mentions masked. The [original Japanese rubric and worked example](feature-design.md) show the prompt and scoring order. Both models reused the stored ratings or embeddings they needed. The exact LLM version and sampling settings were unavailable.

Historical reactions had to be observed before the target post was published. The reference panel for recent topics was reconstructed later from posting timestamps. It can only approximate contemporaneous discussion. The model excludes the target post's reactions and views, the author's follower count at collection and the elapsed observation time.

For each block other than text and image embeddings, the pipeline subtracts the training mean, divides by the training population standard deviation per column, then divides by the square root of the block width. Constant training columns use a scale of one. The full model uses all 1,562 features. The second model retrains on the remaining 1,554 after dropping the ratings.

Both models fit `log1p(likes)` with Ridge regression using `alpha=1`, solver `lsqr` and tolerance `1e-6`. The primary evaluation applies `expm1`, rounds to the nearest integer with ties to even and clips negative estimates to zero.

## Reconstruct the primary comparison

For each author, select the two posts closest to 48 hours old at observation. Break distance ties by ascending post ID. Of 275 new authors, 255 had at least two posts. Eighteen pairs had equal observed counts. That left 237 pairs, each from a different author. The outcome is the post with more likes at observation. A correct choice earns one point, a predicted tie earns half a point and a wrong choice earns zero.

| With ratings ↓ / Without ratings → | Wrong | Tie | Correct | Total |
|---|---:|---:|---:|---:|
| Wrong | 80 | 3 | 17 | 100 |
| Tie | 3 | 2 | 1 | 6 |
| Correct | 22 | 5 | 104 | 131 |
| Total | 105 | 10 | 122 | 237 |

The model with ratings scored `131 + 6/2 = 134`. The reduced model scored `122 + 10/2 = 127`. Dividing the seven-point difference by 237 gives **+2.95 percentage points**. The baseline for random choices is 50%.

The [paired bootstrap](../postrank/metrics.py) resamples authors with replacement 20,000 times using NumPy's `default_rng(42)`. Because each author contributes one pair, drawing multinomial counts over the nine cells preserves the joint outcomes. The 2.5th and 97.5th percentiles give a **95% interval of −2.32 to +8.23 percentage points**. This interval captures variation across evaluation authors with the fitted models and saved ratings held fixed.

The rule required the entire interval to lie above zero for evidence of improvement, or below zero for evidence of deterioration. It crossed zero. An exact two-sided sign-flip test, assuming the two models' outcomes are exchangeable within each pair, gave **p = 0.3172**. These results leave the effect uncertain.

## What went wrong and what to check next

- **Counts and ordering answer different questions.** On all 751 evaluation posts, the full model had a Spearman correlation of 0.295, mean absolute error of 1,377.2 likes and median absolute error of 23. Its maximum prediction was 602 likes, although 98 posts had at least 1,000. The training-median baseline had mean absolute error of 1,379.6 and median absolute error of 17.
- **History changed across cohorts.** Ordinary historical observations were available for 391 training posts and no replication posts. All replication posts had prior ranking history. Within every scored pair, the eight history features were identical, so their additive terms cancel when subtracting unrounded Ridge scores. The history-only model tied on all 237 pairs. Refitting after removing history can still change the other coefficients.
- **Observation windows varied.** In the subset of 81 pairs where both posts were observed 42–54 hours after publication, the full model scored 65.43% versus 50.00% without ratings. This was one of several overlapping secondary comparisons with no multiplicity correction. A follow-up could collect a separate cohort at a fixed observation age.
- **The regression comparison was exploratory.** Elastic Net scored highest on the paired task among five fixed regressors (62.03%). Random Forest had the greatest overlap between its predicted and observed top 10% (19.7%, allocating tied boundary positions fractionally). The primary claim concerns the two Ridge models. See the [holdout report](../reports/holdout.json) for all feature removals and regressors.

## Learning to rank

The [follow-up plan](ranking-plan.md) specified the models after the first holdout results were known. The [ranking experiment](../postrank/ranking.py) reused the same split, preprocessing and 237 pairs. All models used 1,562 columns. This analysis is exploratory. Its results leave the primary comparison unchanged.

In the original experiment, rounding predictions to integer counts sometimes produced ties. Here every model ranks posts by its continuous score. For instance, Elastic Net scored 62.03% after rounding and 62.45% before rounding. Only models trained to estimate counts have a meaningful error in units of likes.

### Training objectives

- **Ridge and Elastic Net** regress on `log1p(likes)`. Ridge uses the original settings. Elastic Net uses `alpha=0.01` and `l1_ratio=0.5`.
- **Pairwise logistic regression** trains on feature differences. A pair contributes the winner's vector minus the loser's with label 1, then its negative with label 0. Each orientation gets half the pair's weight. The fit uses `C=1`, no intercept and the L-BFGS solver with up to 2,000 iterations.
- **Multilayer perceptron (MLP)** predicts the standardized log count and minimizes mean squared error. Training-set statistics map the prediction back to the log scale.
- **[RankNet](https://www.microsoft.com/en-us/research/publication/learning-to-rank-using-gradient-descent/)** learns a score for each post. For each pair the loss is `log(1 + exp(score_loser − score_winner))`. A larger lead for the observed winner reduces this loss.

The [pair builder](../postrank/learners.py) enumerates all training pairs within an author and skips equal like counts. That yields 467 pairs from 165 authors. Each author's weights sum to one in both ranking objectives. An author with three eligible pairs contributes one third per pair. Evaluation still uses only one pair per author.

The networks share a 32-unit hidden layer, ReLU, dropout of 0.2 and one scalar output. Both use PyTorch on CPU and 60 full-batch epochs of AdamW with learning rate 0.003 and weight decay 0.01. Each network trains five times with seeds 42 through 46. The final order uses the mean of the five scores per post. The [report](../reports/ranking.json) retains the individual runs.

| Model | All 237 pairs | Both text only, 141 pairs | Difference from Ridge on all pairs | 95% interval for the difference |
|---|---:|---:|---:|---:|
| Ridge | 56.54% | 58.87% | Reference | — |
| Elastic Net | 62.45% | 65.96% | +5.91 pp | −0.42 to +12.24 pp |
| Pairwise logistic regression | 58.65% | 60.28% | +2.11 pp | −4.64 to +8.86 pp |
| MLP | 56.54% | 56.74% | 0.00 pp | −4.22 to +4.22 pp |
| RankNet | 55.70% | 52.48% | −0.84 pp | −8.44 to +6.75 pp |

The intervals use the same 20,000 paired bootstrap draws per comparison as the primary analysis. None excludes zero. Even two models with identical accuracy can disagree on particular posts. The MLP got 13 pairs right that Ridge missed and missed 13 that Ridge got right. See [the follow-up in Japanese](ranking.md).

## How the browser compares drafts

Open [web/index.html](../web/index.html) from a local copy of the repository. Switch between English and Japanese, then type two Japanese drafts by the same author. The comparison updates locally as you edit. Entering eight scores from 1 to 10 for each draft enables a second comparison based on your judgments. The interface language only changes the labels. Both models were trained on Japanese posts.

The browser uses two small linear models trained separately in [portable.py](../postrank/portable.py). Of the original 507 training posts, 368 were text only and came from 161 authors. Of those authors, 125 contributed 267 eligible training pairs. The models use the same pair weighting as the full linear ranker, with a separate column standardizer fitted on these 368 rows.

The [browser scorer](../web/score.js) applies Unicode NFKC normalization, normalizes line endings and trims surrounding whitespace. It counts Unicode code points. The 14 inputs consist of four counts, five indicators and five proportions.

| Inputs | Measurement |
|---|---|
| Four counts | Characters, line breaks, Japanese periods (`。`) and Japanese commas (`、`) |
| Five indicators | Presence of a question mark, exclamation mark, Japanese quotation mark or ellipsis (`...`), and whether the draft ends in `。` |
| Five proportions | Shares of hiragana, katakana, kanji, ASCII letters or digits, and spaces or tabs |

The optional model adds the eight rubric scores, bringing the total to 22. Each model has its own [fitted coefficients and scales](../web/model.js). Neither model processes images, retrieves prior posts or calls an LLM.

### Worked example with a cat

In the default style mode, compare `猫が会議に参加した。` (The cat joined the meeting.) with `猫が会議に参加した？` (Did the cat join the meeting?). Only the final character changed. Three features contribute to the difference.

| Feature | Draft A | Draft B | Contribution to A minus B |
|---|---:|---:|---:|
| Number of Japanese periods | 1 | 0 | −0.1478 |
| Contains a question mark | 0 | 1 | +0.5331 |
| Ends in a Japanese period | 1 | 0 | −0.2233 |

For each row the contribution is `coefficient × (value_A − value_B) / training_scale`. The training means cancel. Adding the contributions gives **+0.1620**, so the model favors A. Negative totals favor B. Absolute differences up to `1e-12` count as ties. This margin describes how the fitted model ranks the drafts. It cannot tell us the effect of changing punctuation on a reader.

### What was validated

The evaluation filtered the original 237 pairs down to the 141 pairs with text on both sides and no image. It kept the original pair selection. The style model answered 85 correctly (60.28%). The model using eight additional **stored LLM ratings** answered 87 correctly (61.70%). Neither produced ties. Both models got 73 pairs right and 42 wrong. The extra ratings corrected 14 errors and introduced 12, for a difference of +1.42 percentage points (95% paired interval −5.67 to +8.51). To check the interval, call `postrank.metrics.compare([[42,0,12],[0,0,0],[14,0,73]])`. The historical results do not establish the accuracy of user-entered ratings. The full pairwise model above also scored 60.28% on this subset, but it was trained on a different set of posts and inputs. Matching totals do not imply matching predictions.

## Related work

[Tan, Lee and Pang (2014)](https://aclanthology.org/P14-1017/) compared retweet counts for English tweets sharing both author and URL. Here two posts can discuss different topics, use different images and reach different audiences. The study measures the predictive value of ratings for observed likes. It cannot isolate a causal effect of rewriting a post.

[Martin et al. (2016)](https://arxiv.org/abs/1602.01013) examined the limits of predicting retweet cascades, including the role of past engagement. [Khosla et al. (2014)](https://people.csail.mit.edu/khosla/papers/www2014_khosla.pdf) examined visual and social predictors of Flickr views. The history-only and image-removal comparisons here address similar questions with a different outcome.

[Masukawa et al. (2023)](https://www.anlp.jp/proceedings/annual_meeting/2023/pdf_dir/A10-2.pdf) studied Japanese retweet counts and how predictions changed when phrases were removed. The primary comparison here drops the eight ratings while retaining the original text embedding. [Zheng et al. (2023)](https://papers.nips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html) documented biases in LLM judgments of chatbot answers. The browser models offer an exploratory comparison of simple surface cues with and without rubric scores. [Wu, Zhao and Canny (2025)](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2025/EECS-2025-55.html) studied how readers respond to popularity and normative feedback. The present study measures observed engagement, leaving perceived writing quality unmeasured.

[BibTeX](references.bib) · [Detailed comparison in Japanese](related-work.md)

## Reproduce the public analysis

Follow the [installation instructions](../README.en.md#run-the-public-checks). From the project root, run the following commands.

```sh
python -m postrank audit
python -m postrank.ranking --audit
python -m postrank.figure
python -m postrank demo
python -m unittest discover -s tests -v
```

The first audit recalculates the paired statistics from the [discovery](../reports/discovery.json) and [holdout](../reports/holdout.json) tables. The ranking audit checks the joint outcome tables, reference margins, rates, differences and intervals in the [follow-up report](../reports/ranking.json). Both audits run without PyTorch. The figure command regenerates the comparison chart. The demo trains on 96 synthetic posts from 32 fictional authors and evaluates 48 posts from 16 other authors.

To bundle the offline page into a single file, run `python -m postrank.bundle OUT.html` with a fresh output path. The original page already works directly from the local `web` folder.

To train all five follow-up models on synthetic data, install PyTorch via the optional requirements file.

```sh
python -m pip install -r requirements-rank.txt
python -m postrank.ranking
```

The primary joint tables are sufficient to verify the paired difference, interval and exact test. The browser file contains aggregate totals and coefficients. Verifying the historical per-pair browser predictions, original extraction, individual errors and overall correlations requires the private snapshot.

## Use your own data

Save the following six arrays in one NPZ, in the same row order. Use NumPy arrays with explicit dtypes. The loader disables pickle.

| Key | Shape and type | Meaning |
|---|---|---|
| `X` | `(n, 1562)`, float64 | One feature row per post, before training-set standardization |
| `y` | `(n,)`, int64 | Nonnegative observed like counts |
| `key` | `(n,)`, Unicode | Unique, nonempty post keys |
| `author` | `(n,)`, Unicode | Consistent author keys, disjoint across cohorts |
| `age` | `(n,)`, float64 | Hours since posting at observation, from 24 to 168 inclusive |
| `new` | `(n,)`, bool | False for training, True for evaluation |

Deduplicate normalized text, keep at most three posts per author and enforce observation cutoffs before creating the archive. The evaluation needs at least one pair with distinct like counts. The optional `--discovery` mode requires at least five training authors.

To exercise the file format with synthetic data, run these commands in a directory where `example.npz` is unused.

```sh
python -c "import numpy as np; from postrank.dataset import synthetic; np.savez('example.npz', **vars(synthetic()))"
python -m postrank custom example.npz
```

With the optional ranking dependencies installed, `python -m postrank.ranking --custom example.npz` also fits the five follow-up models. The ranking objectives require at least one within-author training pair with different counts.

For holders of the private snapshot, `SNAPSHOT` points to the parent directory of `results/features.npz`, `results/pairs.csv` and `data/sample_all.jsonl`. The loader checks the three SHA-256 hashes in the [protocol](protocol.md) and verifies row alignment. Use fresh output paths for each run.

```sh
python -m postrank study "$SNAPSHOT" --extended --out rerun-holdout.json
python -m postrank study "$SNAPSHOT" --discovery --extended --out rerun-discovery.json
python -m postrank audit rerun-holdout.json rerun-discovery.json
```

To regenerate the ranking report and the browser coefficients from the same snapshot, use separate output files. The browser training command also reads the original text to compute style features.

```sh
python -m postrank.ranking --study "$SNAPSHOT" --out rerun-ranking.json
python -m postrank.portable "$SNAPSHOT" --out rerun-model.js
```
