# PropValue: Bengaluru House Price Prediction

A machine learning project that estimates the **asking price** of a home in Bengaluru from its location, area
type, size, bedrooms and bathrooms. It covers the full workflow: cleaning raw listings, exploring the data,
comparing three regression models with cross-validation, testing the chosen model once on unseen data, and
serving it in a Streamlit web app.

![PropValue prediction page](docs/screenshots/predict.jpg)

---

## 1. Problem statement

Home buyers and sellers in Bengaluru often have no quick way to judge whether an asking price is reasonable.
Prices vary hugely by neighbourhood: among locations with at least 20 listings, the most expensive costs about
4.7× more per square foot than the cheapest. This project learns from about 13,000 real property listings to
give a rough, data-based estimate of what a home with given features would be listed for.

## 2. Objectives

- Clean a messy real-world dataset (mixed units, ranges like `1133 - 1384`, inconsistent location names,
  impossible values).
- Explore the data and find what drives price.
- Compare **Linear Regression**, **Decision Tree** and **Random Forest** fairly, using 5-fold cross-validation.
- Measure the chosen model honestly on a test set that is used **only once**.
- Avoid data leakage: split the data before fitting anything that learns from it.
- Serve predictions from a saved model through a simple web app, with input validation and clear limitations.

## 3. Tech stack

| Purpose | Tools |
|---|---|
| Language | Python 3.13 |
| Data analysis | Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| Machine learning | scikit-learn (Pipeline, ColumnTransformer, OneHotEncoder, cross-validation) |
| Model saving | joblib |
| Web app | Streamlit |
| Notebooks | Jupyter |
| Testing | pytest, Streamlit AppTest |
| Version control | Git, GitHub |

## 4. Project structure

```
propvalue/
├── app.py                     # Streamlit entry point (navigation between 4 pages)
├── app_pages/
│   ├── home.py                # what the app does, how it works, disclaimer
│   ├── predict.py             # input form -> estimated price
│   ├── model_info.py          # chosen model, metrics, algorithm comparison
│   └── insights.py            # EDA charts with takeaways
├── src/
│   ├── data_preprocessing.py  # cleaning, train/test split, outlier removal
│   ├── train_model.py         # model comparison, final training, test evaluation
│   └── predict.py             # load saved model, validate input, predict
├── notebooks/                 # 01 exploration → 05 evaluation, run in order
├── tests/                     # 43 pytest tests
├── models/
│   ├── best_model.joblib      # saved pipeline (preprocessing + Random Forest)
│   └── metrics.json           # cross-validation and test results
├── reports/figures/           # charts produced by the notebooks
├── docs/screenshots/          # app screenshots for this README
├── data/                      # not in Git: download the dataset (see Installation)
│   ├── raw/
│   └── processed/
└── requirements.txt
```

## 5. Dataset

- **Source:** [Bengaluru House Price Data](https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data)
  on Kaggle (originally from a MachineHack competition). See the Kaggle page for the licence and terms of use.
  The data file is **not included** in this repository.
- **Size:** 13,320 listings, 9 columns: `area_type`, `availability`, `location`, `size`, `society`,
  `total_sqft`, `bath`, `balcony`, `price`.
- **Target:** `price`, in **lakhs** (1 lakh = Rs 1,00,000; 100 lakh = Rs 1 crore).
- **Important:** these are **advertised listing prices**, not registered sale (transaction) prices. Asking
  prices can differ from what homes actually sell for, so the model predicts asking prices only.

## 6. Data preprocessing

All cleaning lives in [`src/data_preprocessing.py`](src/data_preprocessing.py). Rules that look at one row at
a time run on the whole dataset; anything that learns from the data runs on the training set only.

| Step | Rows left |
|---|---|
| Raw data | 13,320 |
| Remove exact duplicate rows | 12,791 |
| Keep the 6 needed columns; drop rows with missing values | 12,717 |
| Tidy location names (extra spaces, case variants, stray numbers); extract `bhk` from `size` ("2 BHK" → 2) | |
| Convert `total_sqft`: ranges become their midpoint; other units (sq. yards, acres…) are dropped | 12,671 |
| Remove homes with less than 300 sqft per bedroom (e.g. 43 bedrooms in 2,400 sqft) | 11,937 |
| Remove homes with more than 2 bathrooms beyond the bedroom count | **11,928** |

Then:

1. **Split** 80/20 into training (9,542) and test (2,386) sets with a fixed random seed.
2. **Remove price outliers from the training set only:** listings in the bottom or top 1% of price per sqft
   (below about Rs 2,500 or above about Rs 21,700) are dropped, leaving **9,350** training rows. The test set
   is never filtered, so the test score reflects real, messy listings.
3. **Inside the model pipeline** (fitted on training data only):
   - `location` and `area_type` are one-hot encoded. Locations with fewer than 10 training listings are grouped
     into one "infrequent" category, and locations never seen in training are treated the same way, so the
     model never crashes on a new name.
   - For the log-target models, both price and area are log-transformed.

**Final features:** `location`, `area_type`, `total_sqft`, `bhk`, `bath`.

## 7. Exploratory data analysis

Full analysis: [`notebooks/03_eda.ipynb`](notebooks/03_eda.ipynb). Figures are in
[`reports/figures/`](reports/figures/).

| Finding | Evidence |
|---|---|
| Prices are strongly right-skewed | Median 70 lakh, mean 106 lakh; 69% of listings are under Rs 1 crore |
| Area is the strongest single driver | Correlation between area and price: 0.81 |
| Location matters a lot | Rajaji Nagar ~Rs 13,900/sqft vs Chandapura ~Rs 2,900/sqft (4.7×) |
| Price jumps at 4 BHK | Median price: 1 BHK 35 lakh, 2 BHK 55, 3 BHK 90, 4 BHK 220 lakh |
| Bedrooms and bathrooms overlap | Correlation between `bhk` and `bath`: 0.87 |

![Price distribution](reports/figures/price_distribution.png)
![Location comparison](reports/figures/location_prices.png)

## 8. Algorithms

| Algorithm | How it works | Why include it |
|---|---|---|
| **Linear Regression** | Fits one weight per feature and adds them up | Simple, explainable baseline |
| **Decision Tree** | Splits the data with yes/no questions (e.g. "area > 1,500?") | Captures non-linear patterns; easy to overfit |
| **Random Forest** | Averages 100 trees, each trained on a random sample of rows | Usually more accurate and stable than a single tree |

Each algorithm was tried 4 ways: with or without `area_type`, and predicting either `price` or `log(price)`.
That makes 12 combinations, all wrapped in a scikit-learn `Pipeline`, so preprocessing is re-fitted inside
every cross-validation fold and no information leaks between folds.

**Selection rule, fixed before looking at results:** the lowest 5-fold cross-validated MAE on the training set.

## 9. Results

### Cross-validation (training set, 5 folds): best version of each algorithm

| Algorithm | Features | Target | MAE (lakh) | RMSE (lakh) | R² | Train R² |
|---|---|---|---|---|---|---|
| **Random Forest** | 4 features + area_type | log(price) | **26.67** | 62.40 | 0.696 | 0.938 |
| Linear Regression | 4 features + area_type | log(price) | 28.40 | 68.09 | 0.639 | 0.642 |
| Decision Tree | 4 features + area_type | log(price) | 29.95 | 69.57 | 0.623 | 0.805 |

All 12 runs are in [`models/metrics.json`](models/metrics.json). Adding `area_type` lowered MAE in all 6
comparisons. Plain Linear Regression on price had the best RMSE (60.88) and R² (0.708) but a worse MAE (31.07),
so it was not selected under the rule above.

### Test set (2,386 unseen listings, evaluated once)

| Metric | Random Forest | Baseline (always predict the median) |
|---|---|---|
| MAE | **34.5 lakh** | 63.5 lakh |
| RMSE | **106.1 lakh** | 157.8 lakh |
| R² | **0.51** | −0.07 |
| Median % error | **16.3%** | 40% |

- **Half of the estimates are within 16%** of the listed price; 57% are within 20%.
- The test score is lower than cross-validation mostly because of **52 extreme listings (2.2% of the test set)**
  whose price per sqft is outside the range the model was trained on. They cause 60% of the squared error.
  Without them, test MAE is 27.5 lakh and R² is 0.71, close to the cross-validation result.
- Accuracy depends on how often a location appears: median error is 13.8% for common locations, 25.1% for
  rare ones and 31.5% for locations never seen in training.

![Actual vs predicted](reports/figures/actual_vs_predicted.png)
![Error by price range](reports/figures/error_by_price_range.png)

## 10. Screenshots

| Home | Estimate a price |
|---|---|
| ![Home page](docs/screenshots/home.jpg) | ![Prediction page](docs/screenshots/predict.jpg) |
| **Model info** | **Data insights** |
| ![Model info page](docs/screenshots/model_info.jpg) | ![Data insights page](docs/screenshots/insights.jpg) |

## 11. Installation

Requires **Python 3.13** (other 3.x versions may work but are untested).

```powershell
git clone https://github.com/DigitalEyeDev/PropValue.git
cd PropValue
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Download `Bengaluru_House_Data.csv` from the
[Kaggle page](https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data) and save it as:

```
data/raw/Bengaluru_House_Data.csv
```

The trained model (`models/best_model.joblib`) is included, so the app works without retraining. Keep
scikit-learn at the version in `requirements.txt`: a saved model may not load under a different version.

## 12. How to run

Run each command from the project folder with the virtual environment active.

| Task | Command | Time |
|---|---|---|
| Clean and split the data | `python src/data_preprocessing.py` | seconds |
| Compare models, train and save the best one | `python -m src.train_model` | ~2 min |
| Start the web app | `streamlit run app.py` | |
| Run all tests | `python -m pytest` | ~1 min |

The notebooks in `notebooks/` walk through the same steps with explanations. Run them in order (01 → 05) and
select the `.venv` kernel.

### Tests

| What is tested | File |
|---|---|
| Area parsing, location cleaning, cleaning rules, outlier removal | `tests/test_data_preprocessing.py` |
| Every model handles unseen locations; metric calculation | `tests/test_train_model.py` |
| Model loading and caching, valid predictions, repeatable output, location matching | `tests/test_predict.py` |
| Invalid input: unknown location, bad area type, impossible sizes, NaN, booleans | `tests/test_predict.py` |
| Every app page loads; prediction, error and warning messages appear in the UI | `tests/test_app.py` |

## 13. Limitations

- **Listing prices, not sale prices**, from a dataset that is several years old. Estimates do not reflect
  today's market.
- **Expensive homes are under-estimated:** by about 15% between Rs 2–5 crore and by about 48% above Rs 5 crore.
  Homes under 50 lakh are over-estimated by about 13%.
- **Rare locations are less accurate:** locations with fewer than 10 training listings have about double the
  typical error. The app warns the user when this applies.
- **Missing information:** floor, building age, amenities, parking and exact address are not in the data, so
  they cannot affect the estimate.
- The app is meant as a learning project and a rough guide, not a valuation or financial advice.

## 14. Future improvements

- Use registered sale prices (for example from property registration records) instead of listing prices.
- Add features such as distance to the city centre or metro stations, building age and amenities.
- Tune Random Forest settings (tree depth, leaf size) with a cross-validated grid search.
- Try gradient boosting models and compare them under the same selection rule.
- Show a prediction interval for each estimate instead of one typical range for all homes.
- Retrain regularly on fresh listings.
