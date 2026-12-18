import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

st.set_page_config(page_title="KNN Fruit Classification", page_icon="🍎", layout="wide")

st.title("🍎 KNN Fruit Classification")
st.write("Classify a fruit as Apple or Orange using its weight and size.")

st.sidebar.header("Dataset")
uploaded_file = st.sidebar.file_uploader(
    "Upload fruit_classification_100_records.csv", type=["csv"]
)

if uploaded_file is None:
    st.info(
        "Upload your fruit CSV file to start. It must contain these columns: "
        "`Weight_g`, `Size_cm`, and `Fruit`."
    )
    st.stop()

try:
    df = pd.read_csv(uploaded_file)
except Exception as exc:
    st.error(f"Could not read the CSV file: {exc}")
    st.stop()

required_columns = ["Weight_g", "Size_cm", "Fruit"]
missing_columns = [column for column in required_columns if column not in df.columns]
if missing_columns:
    st.error(
        "The CSV is missing required column(s): "
        + ", ".join(missing_columns)
        + ". Please check the column names."
    )
    st.stop()

st.success(f"Dataset loaded successfully — {len(df)} records found.")

# Keep only the columns used by the notebook's KNN model.
data = df[required_columns].copy()
data["Weight_g"] = pd.to_numeric(data["Weight_g"], errors="coerce")
data["Size_cm"] = pd.to_numeric(data["Size_cm"], errors="coerce")
data["Fruit"] = data["Fruit"].astype("string").str.strip()
data["Fruit"] = data["Fruit"].replace("", pd.NA)

# Clean missing values and duplicate rows.
for column in ["Weight_g", "Size_cm"]:
    if data[column].notna().any():
        data[column] = data[column].fillna(data[column].median())

if data["Fruit"].notna().any():
    data["Fruit"] = data["Fruit"].fillna(data["Fruit"].mode().iloc[0])

data = data.dropna(subset=required_columns).drop_duplicates().reset_index(drop=True)

if len(data) < 5:
    st.error("At least 5 valid records are required to train and test the model.")
    st.stop()

if data["Fruit"].nunique() < 2:
    st.error("The Fruit column must contain at least two different fruit categories.")
    st.stop()

st.subheader("1. Dataset Preview")
col1, col2, col3 = st.columns(3)
col1.metric("Records after cleaning", len(data))
col2.metric("Fruit categories", data["Fruit"].nunique())
col3.metric("Duplicate rows removed", len(df[required_columns]) - len(data))
st.dataframe(data.head(10), use_container_width=True)

with st.expander("Explore dataset"):
    left, right = st.columns(2)
    with left:
        st.write("Fruit category counts")
        st.dataframe(data["Fruit"].value_counts().rename("Count"))
        st.write("Statistical summary")
        st.dataframe(data[["Weight_g", "Size_cm"]].describe())
    with right:
        st.write("Missing values after cleaning")
        st.dataframe(data.isna().sum().rename("Missing values"))

st.subheader("2. Fruit Visualization")
fig, ax = plt.subplots(figsize=(8, 5))
sns.scatterplot(data=data, x="Weight_g", y="Size_cm", hue="Fruit", s=80, ax=ax)
ax.set_title("Fruit Weight vs Size")
ax.set_xlabel("Weight (grams)")
ax.set_ylabel("Size (cm)")
ax.grid(True, alpha=0.3)
st.pyplot(fig)
plt.close(fig)

# Prepare and train the KNN model, following the notebook's 80/20 split and k=3.
X = data[["Weight_g", "Size_cm"]]
y = data["Fruit"].astype(str)
class_counts = y.value_counts()
stratify_target = y if class_counts.min() >= 2 else None

try:
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify_target,
    )
except ValueError as exc:
    st.error(f"Could not split this dataset for training: {exc}")
    st.stop()

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

k = min(3, len(X_train))
model = KNeighborsClassifier(n_neighbors=k)
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

st.subheader("3. Model Evaluation")
st.metric("KNN Model Accuracy", f"{accuracy * 100:.2f}%")
st.caption(f"Training records: {len(X_train)} | Testing records: {len(X_test)} | Neighbors (k): {k}")

report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
st.write("Classification report")
st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)

fig_cm, ax_cm = plt.subplots(figsize=(6, 4))
labels = sorted(y.unique())
cm = confusion_matrix(y_test, y_pred, labels=labels)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
disp.plot(ax=ax_cm, cmap="Greys", colorbar=False)
ax_cm.set_title("KNN Confusion Matrix")
st.pyplot(fig_cm)
plt.close(fig_cm)

st.write("Actual vs Predicted (test data)")
results = pd.DataFrame({"Actual Fruit": y_test, "Predicted Fruit": y_pred})
st.dataframe(results.reset_index(drop=True), use_container_width=True)

st.subheader("4. Predict a New Fruit")
st.write("Enter the weight and size of a fruit to predict its category.")
default_weight = float(data["Weight_g"].median())
default_size = float(data["Size_cm"].median())

with st.form("fruit_prediction_form"):
    weight = st.number_input(
        "Weight (grams)", min_value=0.1, value=max(0.1, default_weight), step=1.0
    )
    size = st.number_input(
        "Size (cm)", min_value=0.1, value=max(0.1, default_size), step=0.1
    )
    submitted = st.form_submit_button("Predict Fruit")

if submitted:
    new_fruit = pd.DataFrame({"Weight_g": [weight], "Size_cm": [size]})
    new_fruit_scaled = scaler.transform(new_fruit)
    prediction = model.predict(new_fruit_scaled)[0]
    st.success(f"Predicted Fruit: **{prediction}**")
    st.write(f"Input details: {weight:g} grams and {size:g} cm")

st.caption("Model: K-Nearest Neighbors (KNN) | Features: Weight_g, Size_cm | k = 3 (or fewer if training data is small)")
