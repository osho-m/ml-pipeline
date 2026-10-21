# Inspect the Titanic pipeline

Launch [the classification notebook](../ml_pipeline.ipynb) from the repository root. If the first import fails, check which module Python found.

```python
import transformers
print(transformers.__file__)
```

The path should end in this checkout's [transformers.py](../transformers.py). If it points into `site-packages`, restart the kernel from the repository directory before importing the classes.

## Follow the feature columns

The notebook drops `who` and `adult_male` when loading the data. In `FeatureExtractor.transform`, the code adds those columns to a copy and returns the original frame. To check which fields actually pass through, run this after the split.

```python
out = FeatureExtractor().fit_transform(X_train)
print(out.columns.difference(X_train.columns).tolist())  # []
```

The later encoder reads the columns in `CATEGORICAL`, which the notebook computes before the pipeline runs. If you change the extractor, review that list too.

## Read the score

[The ROC-AUC helper](../functions.py) uses the second probability column. Check `pipe.classes_` after fitting to confirm which class it represents. With the notebook's 0/1 survival labels, column 1 is the estimated probability of survival.
