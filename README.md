# TremorTrack 2.0

Earthquake magnitude predictor built with Streamlit. A Random Forest model trained on USGS global earthquake data predicts the magnitude from location and seismic parameters, and a visualization page explores 50 USGS ShakeMap datasets.

![Actual vs predicted magnitude](actual_vs_predicted.png)

## Features

- **Prediction:** enter location parameters (latitude, longitude, depth) and seismic parameters to get a predicted magnitude.
- **Visualization:** depth–magnitude correlation, a 3D depth/magnitude/intensity view, ground motion analysis, an intensity map, the intensity distribution and a depth vs. intensity heatmap.
- **About:** what the model is and where the data comes from.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

On the first run the app downloads the trained model (`earthquake_magnitude_predictor.pkl`) from Google Drive with `gdown`, so you need an internet connection.

## Files

| File | What it is |
|---|---|
| `app.py` | The Streamlit app |
| `categorical_imputer.pkl`, `numerical_imputer.pkl` | Imputers used to prepare the model input |
| `extracted_datafinal.csv` | ShakeMap data used by the visualization page |
| `actual_vs_predicted.png`, `after dropping unimportant features.png` | Model evaluation plots |

## Data

- USGS global earthquake catalog (model training)
- USGS ShakeMap (visualizations)

Made by [Rizky Eka Haryadi](https://heyeka.io).
