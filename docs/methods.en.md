# Estimating the observed like count of a single post

[Overview](../README.en.md) · [Count metrics](../reports/counts.json) · [日本語](reproduction.md)

## Design and sampling

| Cohort | Authors | Posts | With images | Median age at observation | At least 1,000 likes |
|---|---:|---:|---:|---:|---:|
| Discovery and training | 178 | 507 | 139 | 47.36 hours | 29 (5.7%) |
| Replication | 275 | 751 | 179 | 49.19 hours | 98 (13.0%) |

Public timelines were observed through a mirror of X on December 17 and 18, 2026. The sampling frame favored authors who had previously appeared in a popularity ranking. The study used the first page of each timeline and excluded replies, reposts, quotes, pinned posts and posts containing links. Blank counts were treated as missing, which may underrepresent posts with few reactions.

For replication, 324 of 332 requested timelines yielded parseable pages. Of 3,367 candidates, 439 lacked required counts, 103 were too short and seven were duplicates. From the remaining 2,818 posts, the study kept up to three per author, aged 24–168 hours at observation and closest to 48 hours. All 751 selected posts had complete feature rows. The cohorts shared no authors, post IDs or normalized text. The split tests transfer to new authors. Publication dates overlapped, so performance on future posts remains an open question.

## From one post to 1,562 features

The [encoder](../likecount/encoding.py) accepts precomputed text and image vectors, eight integer scores and contextual inputs. The table uses zero-based Python slices with an exclusive upper bound.

| Columns | Input | Construction |
|---|---|---|
| `0:768` | Text | Frozen EmbeddingGemma 300M vector, normalized to unit length |
| `768:776` | Ratings | Surprise, relatability, originality, vividness, word choice, concision, punchline and willingness to share, each scored 1–10 |
| `776:781` | Posting time | Sine and cosine for time of day and weekday in Japan, plus a weekend flag |
| `781:784` | Attachments | Image flag, video flag and number of attachments capped at four. The evaluation used text and still images only. |
| `784:786` | Recent topics | Maximum normalized character trigram overlap with a separate panel over the preceding 24 hours, plus the fraction of panel posts with any overlap |
| `786:794` | Author history | For ordinary and previously ranked posts separately, record presence, sample size, log of one plus median likes and log of one plus median views |
| `794:1562` | Image | Unit vector from the first image using Apple Vision Feature Print Revision 2, or zeros for a text-only post |

The LLM scored each post individually in randomized order. It received a temporary key and text with URLs and account mentions masked. The [original Japanese rubric and worked example](feature-design.md) show the prompt and scoring order. The regressors used the saved inputs relevant to each configuration. The exact LLM version and sampling settings were unavailable.

Historical reactions had to be observed before the target post was published. The reference panel for recent topics was reconstructed later from posting timestamps. It can only approximate contemporaneous discussion. The model excludes the target post's reactions and views, the author's follower count at collection and the elapsed observation time.

For each block other than text and image embeddings, the pipeline subtracts the training mean, divides by the training population standard deviation per column, then divides by the square root of the block width. Constant training columns use a scale of one. The full model uses all 1,562 features. One ablation omits the eight ratings and retrains on 1,554 columns.

The Ridge models fit `log1p(likes)` with Ridge regression using `alpha=1`, solver `lsqr` and tolerance `1e-6`. The primary evaluation applies `expm1`, rounds to the nearest integer with ties to even and clips negative estimates to zero.

## Fitting and evaluation

The text-only baseline fits a character TF-IDF vocabulary with n-gram lengths two through four on the training texts. The other text baseline uses one fixed embedding per post. Ridge uses alpha 1. Elastic Net uses alpha 0.01 and an L1 ratio of 0.5.

The PyTorch regressor maps 1,562 inputs to a hidden layer with 32 units, ReLU and dropout of 0.2, followed by a single output. It minimizes mean squared error on standardized log counts using full-batch AdamW for 60 epochs on CPU with a learning rate of 0.003 and weight decay of 0.01. We average the five log predictions for seeds 42 through 46 after reversing target standardization. Regression outputs are transformed back with expm1, rounded to the nearest integer with ties to even, and clipped at zero.

Every held-out post contributes one absolute error. We report its mean, its median and the fraction of predictions between half and twice the observation, inclusive. For zero observed likes, only a prediction of zero qualifies. The test set includes authors with a single post. In a separate historical experiment, pairs by the same author were required. Its [original protocol](protocol.md) concerns that auxiliary question. The current analysis reuses those data and is exploratory.

## Reproducing the study

`python -m likecount --audit` checks the public totals, including sums of absolute errors with and without the central observation(s), and counts within the factor-of-two interval. These checks do not reconstruct individual errors. Install the optional [PyTorch requirements](../requirements-mlp.txt) to train the models. Run `python -m likecount` for a synthetic example, or `python -m likecount --custom example.npz` for a feature matrix with the following schema. Both modes omit character TF-IDF because raw texts are unavailable.

| Key | Shape and type | Meaning |
|---|---|---|
| `X` | `(n, 1562)`, float64 | One feature row per post, before training-set standardization |
| `y` | `(n,)`, int64 | Nonnegative observed like counts |
| `key` | `(n,)`, Unicode | Unique, nonempty post keys |
| `author` | `(n,)`, Unicode | Consistent author keys, disjoint across cohorts |
| `age` | `(n,)`, float64 | Hours since posting at observation, from 24 to 168 inclusive |
| `new` | `(n,)`, bool | False for training, True for evaluation |

The original snapshot also contains private text and a historical row index. Its three input hashes are recorded in the [protocol](protocol.md). Holders of that snapshot can run `python -m likecount --study "$SNAPSHOT" --out rerun-counts.json` to refit every regression model.

## Browser example

The standalone page accepts a single Japanese post. It uses a smaller Ridge model trained on 14 surface features of 368 text-only posts, including character count and punctuation. On 572 held-out text-only posts, its MAE was 1,194.0 and its median absolute error was 18. A total of 127 estimates were within a factor of two (22.2%), compared with 151 for the constant training-median baseline. This demo has a different evaluation set from the research comparison. Run `python -m likecount.bundle OUT.html` to generate a local single-file copy.

## Related work

[Tan, Lee and Pang (2014)](https://aclanthology.org/P14-1017/) compared retweet counts for English tweets sharing both author and URL. Here two posts can discuss different topics, use different images and reach different audiences. The study measures the predictive value of ratings for observed likes. It cannot isolate a causal effect of rewriting a post.

[Martin et al. (2016)](https://arxiv.org/abs/1602.01013) examined the limits of predicting retweet cascades, including the role of past engagement. [Khosla et al. (2014)](https://people.csail.mit.edu/khosla/papers/www2014_khosla.pdf) examined visual and social predictors of Flickr views. The history-only and image-removal comparisons here address similar questions with a different outcome.

[Masukawa et al. (2023)](https://www.anlp.jp/proceedings/annual_meeting/2023/pdf_dir/A10-2.pdf) studied Japanese retweet counts and how predictions changed when phrases were removed. The primary comparison here drops the eight ratings while retaining the original text embedding. [Zheng et al. (2023)](https://papers.nips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html) documented biases in LLM judgments of chatbot answers. This study separately measures how excluding rubric scores changes the count error. [Wu, Zhao and Canny (2025)](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2025/EECS-2025-55.html) studied how readers respond to popularity and normative feedback. The present study measures observed engagement, leaving perceived writing quality unmeasured.

[BibTeX](references.bib) · [More on the six papers](related-work.md)
