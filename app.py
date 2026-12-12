import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

st.set_page_config(page_title="Mobile Price Range Prediction", page_icon="📱", layout="wide")

st.title("📱 Mobile Price Range Prediction")
st.write("Predict a mobile phone's price category using a Random Forest classification model.")

FEATURES = [
    "Battery_Power",
    "RAM",
    "Internal_Memory",
    "Screen_Height",
    "Screen_Width",
    "Camera",
    "Processor_Speed",
    "4G",
    "5G",
]
TARGET = "Price_Range"
CATEGORY_NAMES = {0: "Low", 1: "Medium", 2: "High", 3: "Very High"}

st.sidebar.header("Dataset")
uploaded_file = st.sidebar.file_uploader("Upload the mobile price CSV file", type=["csv"])
st.sidebar.caption("Required target column: Price_Range")

if uploaded_file is None:
    st.info("Upload **Mobile_Price_Range_100_Records.csv** using the sidebar to begin.")
    st.markdown(
        "The CSV must contain these columns: " + ", ".join(f"`{c}`" for c in FEATURES + [TARGET])
    )
    st.stop()

try:
    df = pd.read_csv(uploaded_file)
except Exception as exc:
    st.error(f"Could not read the CSV file: {exc}")
    st.stop()

missing_columns = [col for col in FEATURES + [TARGET] if col not in df.columns]
if missing_columns:
    st.error("The uploaded CSV is missing these required columns: " + ", ".join(missing_columns))
    st.stop()

data = df[FEATURES + [TARGET]].copy()
for col in FEATURES + [TARGET]:
    data[col] = pd.to_numeric(data[col], errors="coerce")

st.subheader("Dataset Preview")
st.dataframe(data.head(), use_container_width=True)
c1, c2, c3 = st.columns(3)
c1.metric("Rows", len(data))
c2.metric("Columns", len(data.columns))
c3.metric("Duplicate rows", int(data.duplicated().sum()))

missing = data.isnull().sum()
if missing.sum() > 0:
    st.warning("Missing values were found. Rows containing missing values are removed before model training.")
    st.dataframe(missing[missing > 0].rename("Missing values"))
    data = data.dropna()

data = data.drop_duplicates()
if data.empty:
    st.error("No usable records remain after removing missing and duplicate rows.")
    st.stop()

data[TARGET] = data[TARGET].astype(int)
valid_classes = set(data[TARGET].unique())
if not valid_classes.issubset(set(CATEGORY_NAMES)):
    st.error("Price_Range must contain only 0, 1, 2, or 3.")
    st.stop()

class_counts = data[TARGET].value_counts()
if len(class_counts) < 2 or class_counts.min() < 2:
    st.error("At least two price classes are needed, with at least two records in each class.")
    st.stop()

st.subheader("Price Range Distribution")
distribution = data[TARGET].map(CATEGORY_NAMES).value_counts()
st.bar_chart(distribution)

X = data[FEATURES]
y = data[TARGET]
test_size = st.sidebar.slider("Test data percentage", min_value=10, max_value=40, value=20, step=5) / 100
n_estimators = st.sidebar.slider("Number of trees", min_value=50, max_value=500, value=100, step=50)

try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
except ValueError as exc:
    st.error(f"Unable to split the dataset: {exc}")
    st.stop()

model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

st.subheader("Model Performance")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.2%}")
m2.metric("Precision", f"{precision_score(y_test, y_pred, average='weighted', zero_division=0):.2%}")
m3.metric("Recall", f"{recall_score(y_test, y_pred, average='weighted', zero_division=0):.2%}")
m4.metric("F1-score", f"{f1_score(y_test, y_pred, average='weighted', zero_division=0):.2%}")

left, right = st.columns(2)
with left:
    st.subheader("Confusion Matrix")
    labels = sorted(data[TARGET].unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    label_names = [CATEGORY_NAMES[i] for i in labels]
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=label_names, yticklabels=label_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)
    plt.close(fig)

with right:
    st.subheader("Feature Importance")
    importance = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
    fig, ax = plt.subplots()
    importance.plot(kind="barh", ax=ax)
    ax.set_xlabel("Importance")
    st.pyplot(fig)
    plt.close(fig)
    st.write("Most important feature:", f"**{importance.idxmax()}**")

with st.expander("View classification report"):
    report = classification_report(
        y_test, y_pred, labels=labels,
        target_names=label_names, output_dict=True, zero_division=0
    )
    st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)

st.divider()
st.subheader("Predict a New Mobile Phone")
st.write("Enter the mobile specifications below.")

defaults = {
    "Battery_Power": 4000,
    "RAM": 6000,
    "Internal_Memory": 128,
    "Screen_Height": 1600,
    "Screen_Width": 720,
    "Camera": 48,
    "Processor_Speed": 2.4,
    "4G": 1,
    "5G": 1,
}
labels = {
    "Battery_Power": "Battery Power",
    "RAM": "RAM",
    "Internal_Memory": "Internal Memory",
    "Screen_Height": "Screen Height",
    "Screen_Width": "Screen Width",
    "Camera": "Camera",
    "Processor_Speed": "Processor Speed",
    "4G": "4G (0 = No, 1 = Yes)",
    "5G": "5G (0 = No, 1 = Yes)",
}

values = {}
cols = st.columns(3)
for index, feature in enumerate(FEATURES):
    with cols[index % 3]:
        values[feature] = st.number_input(
            labels[feature],
            value=float(defaults[feature]),
            step=1.0 if feature != "Processor_Speed" else 0.1,
        )

if st.button("Predict Price Range", type="primary"):
    new_mobile = pd.DataFrame([values], columns=FEATURES)
    prediction = int(model.predict(new_mobile)[0])
    st.success(f"Predicted Price Range: **{CATEGORY_NAMES[prediction]}** (Class {prediction})")
