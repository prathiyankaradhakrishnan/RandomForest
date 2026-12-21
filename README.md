# Mobile Price Range Prediction using Random Forest

A Streamlit web application that predicts a mobile phone's price category using a Random Forest classification model.

## Price categories

| Class | Category |
|---:|---|
| 0 | Low |
| 1 | Medium |
| 2 | High |
| 3 | Very High |

## Project files

- `app.py` — Streamlit application.
- `requirements.txt` — Python dependencies.
- `Mobile_Price_Range_100_Records.csv` — dataset file (add this file separately; it was not included with the uploaded notebook).

## Dataset format

Upload the CSV from the sidebar in the app. It must contain these columns:

`Battery_Power`, `RAM`, `Internal_Memory`, `Screen_Height`, `Screen_Width`, `Camera`, `Processor_Speed`, `4G`, `5G`, `Price_Range`.

The `Price_Range` column is the target. Its values must be 0, 1, 2, or 3.

## Run locally

1. Install Python 3.9 or later.
2. Open a terminal in the project folder.
3. Install the required packages:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the Streamlit app:

   ```bash
   streamlit run app.py
   ```

5. Open the local URL shown in the terminal and upload `Mobile_Price_Range_100_Records.csv`.

## Model workflow

1. Load and preview the CSV dataset.
2. Check missing values and duplicate records.
3. Split the data into training and testing sets (default: 80% / 20%).
4. Train a `RandomForestClassifier`.
5. Display accuracy, precision, recall, F1-score, confusion matrix, and feature importance.
6. Enter new mobile specifications to predict the price category.

## Notes

The model is trained when the app runs and uses a fixed random state of 42 for reproducibility. The prediction quality depends on the size, quality, and representativeness of the uploaded dataset.
