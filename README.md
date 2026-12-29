# California Housing

A ridge regression that estimates the median house value of a California district from six census measures.

**Live site and dashboard: https://retrod18.github.io/california_house_price_prediction_model/**

[![California Housing website](docs/hero.jpg)](https://retrod18.github.io/california_house_price_prediction_model/)

## Run locally

```sh
git clone https://github.com/Retrod18/california_house_price_prediction_model.git
cd california_house_price_prediction_model
pip install -r requirements.txt
streamlit run app.py
```

## Results

- Data: 20,640 districts from the 1990 census.
- Five-fold cross-validated R²: **0.53**.
- Half of the estimates land within $45,000 of the real value.
- Location is not one of the six inputs, which limits what the model can know.

## Fixed

`MedHouseVal` is recorded in units of $100,000. The app used to label its prediction in thousands of dollars, so a $212,000 estimate appeared as "$2.12 Thousand Dollars". It now shows the real amount.

## Files

| File | What it does |
| --- | --- |
| `day18.ipynb` | Analysis and training |
| `app.py` | Streamlit app |
| `docs/` | The live website: the saved model running in the browser over a map of every district |
