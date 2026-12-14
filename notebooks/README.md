# Notebooks

This project uses scripts in `src/` instead of notebooks, so that every step runs with one command and gives the
same result on every run (random seed 42):

- **Data exploration:** `python -m src.data_stats` writes the size, class balance and text lengths to
  `results/data_stats.json` and plots them in `results/plots/` (README §4).
- **Training:** `python -m src.tokenizer` and `python -m src.train` (README §5); `python -m src.plot_training`
  draws the loss curves.
- **Evaluation:** `python -m src.evaluate`, `python -m src.unseen_formats` and `python -m src.external_test`
  (README §7).
