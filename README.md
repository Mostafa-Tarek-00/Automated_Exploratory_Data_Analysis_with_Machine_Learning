# Automated Exploratory Data Analysis with Machine Learning

Pick a CSV or Excel file and get, in one run, a cleaned dataset, a distribution plot for every feature, and a trained baseline model with its metrics. Built in 2023 to skip the same first hour of work on every new dataset.

<p align="center">
  <img src="assets/example-distributions.png" width="720" alt="Four automatically generated distribution plots with histograms and density curves">
  <br><sub>Example output on a flight-traffic dataset: one histogram with a density curve per feature</sub>
</p>

## What it does

1. **Load.** A file dialog opens; CSV and `.xlsx` are supported.
2. **Clean automatically.**
   - Text columns that hold numbers (for example `"10"`) become numeric.
   - Other text columns are label-encoded, and the encoders are kept for decoding later.
   - Missing values: if a column has 30% nulls or fewer, those rows are dropped; above 30%, the nulls are filled with the median (numbers) or the mode (text).
3. **Choose columns.** Drop any columns you don't want and pick the target, by index.
4. **Explore.** One histogram with a KDE curve for every feature (Seaborn).
5. **Model.** Train/test split (80/20) and one of six regression models: Linear Regression, Lasso, Ridge, XGBoost, k-nearest neighbors, or SVR.
6. **Evaluate.** R², MAE, MSE, and RMSE on the test split.

## Files

| File | What it is |
|---|---|
| `Automated_Exploratory_Data_Analysis_with_Machine_Learning.py` | The tool |
| `Automated_Exploratory_Data_Analysis_with_Machine_Learning.ipynb` | The same code run on a sample dataset, with its plots |

## Run it

```bash
pip install pandas numpy scikit-learn xgboost seaborn matplotlib openpyxl
python Automated_Exploratory_Data_Analysis_with_Machine_Learning.py
```

Answer the prompts in the terminal: columns to drop (type `NO` to stop), the target column, the problem type, and the algorithm.

## Status and next steps

- **Regression and classification both work end to end** (classification: logistic regression, random forest, XGBoost), on pandas 2 and pandas 3. Classification reports accuracy only.
- The cleaning step has a line written for one dataset (`Length of Stay`); making it generic is the first fix.
- Planned: classification metrics (precision, recall, F1), date columns, and a GUI for predicting new rows.

## License

[MIT](LICENSE)
