# Data

The training data is generated, not downloaded. One command makes it in about 30 seconds (random seed 42):

```bash
python -m src.prepare_data
```

| Folder | Content | In git |
|---|---|---|
| `raw/` | the generated records, the same records with collection errors, and the list of these errors | no |
| `processed/` | the cleaned records, the cleaning log and the train, validation and test splits | no |
| `sample/` | 50 records of each split | yes |
| `external/` | the external test data and its labels, see its [README](external/README.md) | yes |
