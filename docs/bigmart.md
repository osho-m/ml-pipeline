# Two uses of test data in BigMart

The [sales notebook](../ML%20Pipeline%20using%20Scikit%20Learn.ipynb) uses two different tables for evaluation and prediction.

| Input | What you can do with it |
| --- | --- |
| `train_v9rqX0R.csv` | Set aside 25% of the labelled rows with `random_state=0`. The notebook uses `test_y` from this split to calculate RMSE. |
| `test_AbJTz2l.csv` | Generate predictions for new rows. The final cell passes this file directly to `model_pipeline.predict`. |

The first comparison imputes missing values, encodes categories and scales prices before it splits the rows. The held-out rows influence those transformations.

To test the later pipeline on unseen data, run this after defining `model_pipeline`. The custom outlet encoder adds columns to its input, so pass copies.

```python
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

raw = pd.read_csv("train_v9rqX0R.csv")
target = raw.pop("Item_Outlet_Sales")
x_fit, x_eval, y_fit, y_eval = train_test_split(
    raw, target, test_size=0.25, random_state=0
)
model_pipeline.fit(x_fit.copy(), y_fit)
pred = model_pipeline.predict(x_eval.copy())
print(mean_squared_error(y_eval, pred) ** 0.5)
```

This refits the pipeline on the training subset. Run the original full-data fit again before generating predictions for the separate CSV.
