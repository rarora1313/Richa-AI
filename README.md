# Richa-AI · ML fundamentals from scratch 🤖

Core machine-learning algorithms implemented in **pure NumPy**, then **validated against
scikit-learn** — because *using* `model.fit()` and *understanding what it does* are different
skills, and the second one is what interviews and debugging actually test.

📓 **Executed walkthrough:** [`notebooks/ml_from_scratch_demo.ipynb`](notebooks/ml_from_scratch_demo.ipynb)

## What's implemented

| Algorithm | File | Validation (from the executed notebook) |
|---|---|---|
| **Linear regression** — batch gradient descent, internal feature standardisation | [`linear_regression.py`](src/scratch_ml/linear_regression.py) | slope 29.1794 vs sklearn 29.1795; identical R² |
| **Logistic regression** — log-loss gradient descent | [`logistic_regression.py`](src/scratch_ml/logistic_regression.py) | identical decisions to sklearn on 100% of points |
| **K-means** — Lloyd's algorithm, k-means++ seeding, `n_init` restarts | [`kmeans.py`](src/scratch_ml/kmeans.py) | inertia 893.3 vs sklearn 893.3 |

Every claim is enforced by tests, not eyeballed once:

```bash
pip install -r requirements.txt
python -m pytest          # 6 tests: coefficients, decisions, loss curves, inertia
```

## The most instructive bug

While testing k-means, one test failed: only 0.85 agreement with the generating labels. The bug
was in the **test's expectation**, not the code — two of the synthetic blobs genuinely overlap,
and scikit-learn scores the *identical* 0.85 on that data, with the same inertia to one decimal.
Clustering finds structure, not ground truth. That distinction — and knowing where to look when a
number surprises you — is the whole point of building things from scratch.

## Design notes

- Features are standardised inside `fit()` and the weights un-transformed afterwards, so one
  learning rate works across feature scales while `coef_`/`intercept_` stay in original units.
- Loss histories are recorded (`loss_history_`) so convergence is visible, not assumed.
- K-means restarts `n_init` times from fresh k-means++ seeds and keeps the lowest inertia —
  the same remedy scikit-learn uses for local minima.

*scikit-learn appears in tests and the notebook as the reference implementation only — the models
themselves are NumPy all the way down.*
