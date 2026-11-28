import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from sklearn.datasets import load_iris

# Page Configuration
st.set_page_config(
    page_title="Iris Species Classification Studio",
    page_icon="🌸",
    layout="wide"
)

# Species mapping
SPECIES_MAP = {
    0: "Iris Setosa",
    1: "Iris Versicolor",
    2: "Iris Virginica"
}

FEATURE_COLS = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)"
]

# Sidebar: Data Upload & Configuration
st.sidebar.header("1. Upload Training Data")
st.sidebar.markdown(
    "Upload a CSV file containing the 4 Iris feature columns and a `target` column (`0`, `1`, `2`). "
    "If no file is uploaded, the built-in Iris dataset is used automatically."
)
uploaded_train = st.sidebar.file_uploader("Upload Training CSV (e.g., iris.csv)", type=["csv"], key="train")

@st.cache_data
def load_default_iris():
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    return df

if uploaded_train is not None:
    df = pd.read_csv(uploaded_train)
    st.sidebar.success("Custom training dataset loaded!")
else:
    df = load_default_iris()
    st.sidebar.info("Using default Iris dataset (150 samples).")

# Validate training dataset columns
required_cols = FEATURE_COLS + ["target"]
missing_cols = [c for c in required_cols if c not in df.columns]

st.title("🌸 Iris Species Classification App")
st.markdown(
    "Explore the dataset, train and compare **Decision Tree**, **Logistic Regression**, and **K-Nearest Neighbors (KNN)** "
    "models, and predict species for new flower measurements—no coding required."
)

if missing_cols:
    st.error(f"Uploaded dataset is missing required columns: {missing_cols}. Please check your CSV format.")
    st.stop()

# Sidebar: Model Hyperparameters
st.sidebar.header("2. Model Settings")
test_size = st.sidebar.slider("Test Split Ratio", min_value=0.10, max_value=0.50, value=0.33, step=0.01)
max_depth = st.sidebar.slider("Decision Tree Max Depth", min_value=1, max_value=10, value=3, step=1)
n_neighbors = st.sidebar.slider("KNN Number of Neighbors (K)", min_value=1, max_value=30, value=20, step=1)

# Train Models
X = df[FEATURE_COLS]
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42
)

# Scaling for Logistic Regression & KNN
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 1. Decision Tree
model_DecT = DecisionTreeClassifier(criterion="entropy", max_depth=max_depth, random_state=0)
model_DecT.fit(X_train, y_train)

# 2. Logistic Regression
model_Logistic = LogisticRegression(random_state=42)
model_Logistic.fit(X_train_scaled, y_train)

# 3. KNN Classifier
model_KNN = KNeighborsClassifier(n_neighbors=n_neighbors)
model_KNN.fit(X_train_scaled, y_train)

models_dict = {
    "Decision Tree": model_DecT,
    "Logistic Regression": model_Logistic,
    "K-Nearest Neighbors": model_KNN
}

# Main Tabs
tab1, tab2, tab3 = st.tabs([
    "📊 Exploratory Data Analysis (EDA)",
    "⚙️ Model Training & Comparison",
    "🔮 Predict New Samples"
])

# --- TAB 1: EDA ---
with tab1:
    st.subheader("Dataset Overview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Samples", len(df))
    col2.metric("Number of Features", len(FEATURE_COLS))
    col3.metric("Missing Values", int(df.isnull().sum().sum()))

    with st.expander("Preview Raw Data & Summary Statistics", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**First 5 Rows**")
            st.dataframe(df.head(), use_container_width=True)
        with c2:
            st.markdown("**Statistical Summary**")
            st.dataframe(df.describe().round(2), use_container_width=True)

    st.subheader("Visualizations")
    vcol1, vcol2 = st.columns(2)

    with vcol1:
        st.markdown("**Feature Correlation Matrix**")
        fig_corr, ax_corr = plt.subplots(figsize=(6, 4.5))
        cor = df[FEATURE_COLS].corr()
        sns.heatmap(cor, annot=True, fmt=".2f", cmap="viridis", ax=ax_corr)
        st.pyplot(fig_corr)

    with vcol2:
        st.markdown("**Target Class Distribution**")
        fig_dist, ax_dist = plt.subplots(figsize=(6, 4.5))
        counts = df["target"].value_counts().sort_index()
        labels = [f"{idx}: {SPECIES_MAP.get(idx, str(idx))}" for idx in counts.index]
        sns.barplot(x=labels, y=counts.values, palette="viridis", ax=ax_dist)
        ax_dist.set_ylabel("Count")
        ax_dist.set_xlabel("Species")
        st.pyplot(fig_dist)

# --- TAB 2: MODEL COMPARISON ---
with tab2:
    st.subheader("Performance Metrics Comparison")

    cls_results = []
    for name, model in models_dict.items():
        preds = model.predict(X_test) if name == "Decision Tree" else model.predict(X_test_scaled)
        cls_results.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, preds), 4),
            "Precision (Macro)": round(precision_score(y_test, preds, average="macro", zero_division=0), 4),
            "Recall (Macro)": round(recall_score(y_test, preds, average="macro", zero_division=0), 4),
        })

    df_results = pd.DataFrame(cls_results)
    st.dataframe(df_results.style.highlight_max(subset=["Accuracy", "Precision (Macro)", "Recall (Macro)"], color="#d1e7dd"), use_container_width=True)

    st.divider()
    mcol1, mcol2 = st.columns([1, 1.4])

    with mcol1:
        st.subheader("Confusion Matrix")
        selected_cm_model = st.selectbox("Select Model for Confusion Matrix", list(models_dict.keys()), index=0)
        cm_model = models_dict[selected_cm_model]
        cm_preds = cm_model.predict(X_test) if selected_cm_model == "Decision Tree" else cm_model.predict(X_test_scaled)
        cm = confusion_matrix(y_test, cm_preds)

        fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
        class_labels = [SPECIES_MAP.get(c, str(c)) for c in sorted(y.unique())]
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_labels, yticklabels=class_labels, ax=ax_cm)
        ax_cm.set_xlabel("Predicted Label")
        ax_cm.set_ylabel("True Label")
        st.pyplot(fig_cm)

    with mcol2:
        st.subheader("Decision Tree Structure")
        fig_tree, ax_tree = plt.subplots(figsize=(10, 6))
        plot_tree(
            model_DecT,
            feature_names=FEATURE_COLS,
            class_names=[SPECIES_MAP.get(c, str(c)) for c in sorted(y.unique())],
            filled=True,
            rounded=True,
            ax=ax_tree
        )
        st.pyplot(fig_tree)

# --- TAB 3: PREDICTIONS ---
with tab3:
    st.subheader("Predict Species for Unseen Data")
    chosen_pred_model = st.selectbox("Choose Classification Algorithm for Prediction", list(models_dict.keys()), index=0)
    active_model = models_dict[chosen_pred_model]

    pred_mode = st.radio(
        "How would you like to provide input features?",
        ["Upload CSV File (e.g., iris_un.csv)", "Enter Measurements Manually"],
        horizontal=True
    )

    if pred_mode == "Upload CSV File (e.g., iris_un.csv)":
        st.markdown("Upload a CSV file containing the 4 measurement columns without target labels.")

        # Downloadable sample template
        sample_unlabeled = df[FEATURE_COLS].head(10)
        st.download_button(
            label="📥 Download Sample Unlabeled CSV Template",
            data=sample_unlabeled.to_csv(index=False).encode("utf-8"),
            file_name="iris_un_template.csv",
            mime="text/csv"
        )

        uploaded_pred = st.file_uploader("Upload Unlabeled CSV for Prediction", type=["csv"], key="pred")

        if uploaded_pred is not None:
            dt = pd.read_csv(uploaded_pred)
            missing_pred_cols = [c for c in FEATURE_COLS if c not in dt.columns]

            if missing_pred_cols:
                st.error(f"Uploaded file is missing required feature columns: {missing_pred_cols}")
            else:
                X_un = dt[FEATURE_COLS]
                if chosen_pred_model == "Decision Tree":
                    preds = active_model.predict(X_un)
                    probs = active_model.predict_proba(X_un)
                else:
                    X_un_scaled = scaler.transform(X_un)
                    preds = active_model.predict(X_un_scaled)
                    probs = active_model.predict_proba(X_un_scaled)

                result_df = dt.copy()
                result_df["Predicted Code"] = preds
                result_df["Predicted Species"] = [SPECIES_MAP.get(p, str(p)) for p in preds]
                result_df["Confidence (%)"] = np.round(np.max(probs, axis=1) * 100, 2)

                st.success(f"Generated predictions for {len(result_df)} samples using **{chosen_pred_model}**!")
                st.dataframe(result_df, use_container_width=True)

                st.download_button(
                    label="📥 Download Predictions CSV",
                    data=result_df.to_csv(index=False).encode("utf-8"),
                    file_name="iris_predictions.csv",
                    mime="text/csv"
                )
    else:
        st.markdown("Adjust the sliders below to predict the Iris species for a single flower:")
        sc1, sc2, sc3, sc4 = st.columns(4)
        sl = sc1.number_input("Sepal Length (cm)", min_value=0.0, max_value=15.0, value=5.1, step=0.1)
        sw = sc2.number_input("Sepal Width (cm)", min_value=0.0, max_value=15.0, value=3.5, step=0.1)
        pl = sc3.number_input("Petal Length (cm)", min_value=0.0, max_value=15.0, value=1.4, step=0.1)
        pw = sc4.number_input("Petal Width (cm)", min_value=0.0, max_value=15.0, value=0.2, step=0.1)

        if st.button("Predict Species", type="primary"):
            sample_df = pd.DataFrame([[sl, sw, pl, pw]], columns=FEATURE_COLS)
            if chosen_pred_model == "Decision Tree":
                pred = active_model.predict(sample_df)[0]
                prob = active_model.predict_proba(sample_df)[0]
            else:
                sample_scaled = scaler.transform(sample_df)
                pred = active_model.predict(sample_scaled)[0]
                prob = active_model.predict_proba(sample_scaled)[0]

            species_name = SPECIES_MAP.get(pred, str(pred))
            confidence = np.max(prob) * 100
            st.success(f"**Predicted Species:** {species_name} (Class `{pred}`) — **Confidence:** {confidence:.2f}%")
