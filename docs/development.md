[← Time Fluxer](../README.md)

# Development

## Tables and figures

- `scripts/paper_main_table.py --errors` turns the result files into the rows of the table with the
  MSE and MAE of every model, `scripts/paper_counts.py` into the counts in the text, and
  `scripts/paper_ablations.py` into the tables and counts of the ablations,
  `scripts/paper_orders.py` into the errors of trained models under other orders of the variables.
  `scripts/paper_histories.py` prints the errors of one model for every history length.
- `sources/<figure>/plot.py` draws one figure each from the `data.json` that `sources/collect.py`
  writes; `sources/style.py` holds the colors and fonts they share.
  `sources/concept/` and `sources/overview/` are drawings without data. `sources/radar/` is not in
  the paper; the figure of the cost reads its test errors.
- `experiments/probe.py` measures trained models. `experiments/timing.py` measures the training time
  per sample and `experiments/memory.py` the peak memory of whole models on random inputs, both with
  the settings of training, and `experiments/mixers.py` the mixing operations alone.
  `sources/efficiency/data.py` turns their files into the data of the figure.
- `sources/datasets/structure.py` measures the spectrum, the correlations and the autocorrelation of
  the datasets, and `sources/datasets/data.py` turns them into the data of the figure.
  `sources/datasets/order.py` prints the distances between neighbors in the stored order, and
  `sources/solar/regions.py` the gains on Solar by region.

## Tests

```bash
python -m unittest discover tests       # CPU, about a minute
```

The tests of the compiled blocks and of attention at full size need a GPU and are skipped without
one.

## Code style

`pyproject.toml` holds the rules, for ruff 0.6.4:

```bash
ruff format .
ruff check .
shellcheck scripts/*.sh scripts/*.sbatch
```

- Lines have at most 100 characters and strings single quotes. Imports are sorted.
- Every module, class and function has a docstring that starts with one sentence on a line of its
  own; in tests the names say what they check. Shapes are written as `[B, N, D] -> [B, N, D]`.
- Comments above the code are sentences. Comments at the end of a line are short notes in lower
  case.
- Code and comments say what is done and why. Dates, results and decisions belong in the commit
  message.
- Scripts begin with what they do and how to call them.
