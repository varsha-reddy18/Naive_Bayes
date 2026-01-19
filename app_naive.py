import streamlit as st
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, BernoulliNB, MultinomialNB
from sklearn.preprocessing import Binarizer, MinMaxScaler
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

st.set_page_config(page_title="Naive Bayes Classifier", layout="centered")
def load_css(file_name):
    with open(file_name) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css("style_naive.css")

st.title("Naive Bayes Classifier")

iris = load_iris()
X = iris.data
y = iris.target

df = pd.DataFrame(X, columns=iris.feature_names)
df["target"] = y

st.subheader("Dataset Preview")
st.write("First 5 rows of the Iris dataset:")
st.dataframe(df.head())

st.sidebar.header("Model Selection")
model_choice = st.sidebar.radio(
    "Choose Naive Bayes Model",
    (
        "Gaussian Naive Bayes",
        "Bernoulli Naive Bayes",
        "Multinomial Naive Bayes"
    )
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

st.subheader("Model Training & Evaluation")

if model_choice == "Gaussian Naive Bayes":
    st.write("Training **Gaussian Naive Bayes** model")
    model = GaussianNB()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

elif model_choice == "Bernoulli Naive Bayes":
    st.write("Training **Bernoulli Naive Bayes** model (Binarized Data)")
    binarizer = Binarizer(threshold=np.mean(X_train))
    X_train_bin = binarizer.fit_transform(X_train)
    X_test_bin = binarizer.transform(X_test)

    model = BernoulliNB()
    model.fit(X_train_bin, y_train)
    y_pred = model.predict(X_test_bin)

elif model_choice == "Multinomial Naive Bayes":
    st.write("Training **Multinomial Naive Bayes** model (Scaled Data)")
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = MultinomialNB()
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

st.markdown(
    f'<div class="accuracy-box">Accuracy: {accuracy:.2f}</div>',
    unsafe_allow_html=True
)

st.write("### Confusion Matrix")
fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, cmap="Blues", fmt="d", ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
st.pyplot(fig)

st.write("### Classification Report")
st.text(classification_report(y_test, y_pred))
