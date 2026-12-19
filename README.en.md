# Predicting like counts for Japanese posts on X

[日本語](README.md) · [Methods and reproducibility](docs/methods.en.md) · [Aggregate results](reports/counts.json) · [PyTorch worked example](examples/one_post.py)

Given a single post, how close can a regression model get to its observed number of likes? This project extends a seminar experiment on text representation and regression. It tests two changes on the same held-out authors. First, add writing assessments, images, posting conditions and author history. Then vary the regression model, including a PyTorch multilayer perceptron.

## Experiment

The original chapter expanded from 200 to 567 posts and evaluated text models using five folds grouped by author. The extension draws on a separately constructed sample of **1,258 posts**. The models train on 507 posts from 178 authors and predict counts for all 751 posts from another 275 authors. Different sampling procedures prevent direct comparisons of absolute error across the two datasets.

| Regressor | Inputs | Mean absolute error | Median absolute error | Within 0.5–2× the observed count |
|---|---|---:|---:|---:|
| Training median | Always 19 likes | 1,379.6 | **17** | 178 (23.7%) |
| Ridge | Character TF-IDF | 1,380.3 | 26 | 174 (23.2%) |
| Ridge | Text embedding | 1,381.6 | 32 | 172 (22.9%) |
| Ridge | All 1,562 features | 1,377.2 | 23 | 204 (27.2%) |
| Elastic Net | All 1,562 features | **1,375.9** | 19 | **220 (29.3%)** |
| PyTorch MLP | All 1,562 features | 1,381.8 | 27 | 179 (23.8%) |

Elastic Net placed 42 more estimates within a factor of two than the constant baseline. Its MAE was only 3.6 likes lower, and its median absolute error was two likes higher. Large underestimates remain a central limitation. The largest Elastic Net estimate was 745 likes, while 98 posts received at least 1,000 likes.

The full Ridge model placed 204 predictions within the interval. Removing the eight LLM ratings and refitting reduced this count to 196. Removing the image embedding alone yielded 202. These exploratory results cannot establish the value of individual features beyond this sample.

## Pipeline

- [Encode each post](likecount/encoding.py) as 768 text coordinates, eight ratings, 18 context and history variables, and 768 image coordinates. All required vectors are supplied as inputs.
- [Fit regressors](likecount/counts.py) on log-transformed counts. The [MLP](likecount/learners.py) learns a standardized log target using a 32-unit hidden layer and mean squared error. Average the five runs on the log scale after reversing standardization.
- Convert the predicted log count with `expm1`, round to the nearest integer, clip at zero and compare every estimate to its observed count.

## Reproduce the calculations

[Preview the regression demo](docs/preview.png)

After downloading the repository, open [web/index.html](web/index.html) locally to try a lightweight, text-only regression demo for one Japanese post. It is a teaching example with a smaller input set than the research models.

Run the following commands on macOS or Linux with Python 3.12 or 3.14.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m likecount --audit
python -m pip install -r requirements-mlp.txt
python -m likecount
python examples/one_post.py
python -m unittest discover -s tests
```

The audit uses public aggregates. The training demo uses synthetic data. Exact refitting requires the original private snapshot. The source posts, handles, identifiers, attachments and individual embeddings are excluded.

The sampling frame favors previously popular authors. Observation ages range from 24 to 168 hours, and posting dates overlap between cohorts. These results do not measure performance on future posts at a fixed time horizon. The comparison reuses a cohort examined in earlier experiments. OpenAI Codex assisted with coding, text ratings, verification and documentation.
