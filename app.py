import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve

import xgboost as xgb

st.set_page_config(page_title="ML Trainer (Streamlit)", layout="wide")

# ---------------------------
# Helper functions
# ---------------------------
@st.cache_data
def load_csv(uploaded_file):
    return pd.read_csv(uploaded_file)

def basic_info(df):
    st.write("Shape:", df.shape)
    st.write("Columns:")
    st.write(list(df.columns))
    st.write("Head:")
    st.dataframe(df.head())

def draw_confusion_matrix(cm, labels):
    fig, ax = plt.subplots(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    return fig

def download_model_bytes(model):
    bio = BytesIO()
    joblib.dump(model, bio)
    bio.seek(0)
    return bio

def safe_label_encode_series(s):
    le = LabelEncoder()
    try:
        return le.fit_transform(s.astype(str)), le
    except Exception:
        # fallback: map unique values
        mapping = {v:i for i,v in enumerate(s.astype(str).unique())}
        return s.astype(str).map(mapping).values, mapping

# ---------------------------
# Sidebar: File upload & options
# ---------------------------
st.sidebar.header("Dataset & Options")
uploaded = st.sidebar.file_uploader("Upload CSV file", type=["csv"])
use_example = st.sidebar.checkbox("Use example (Iris dataset)", value=False)

if not uploaded and not use_example:
    st.sidebar.info("Upload a CSV or check 'Use example' to load Iris dataset.")
else:
    # load dataframe
    if use_example:
        from sklearn.datasets import load_iris
        iris = load_iris(as_frame=True)
        df = iris.frame
        df['target'] = iris.target
    else:
        df = load_csv(uploaded)

    st.title("Streamlit ML Trainer")
    st.markdown("Quick app to preprocess, train and evaluate classification models.")

    # Show basic info and optional EDA
    st.subheader("1) Data overview")
    with st.expander("Show data & basic info", expanded=True):
        basic_info(df)

    # Let user pick target
    st.subheader("2) Choose target & id columns")
    cols = df.columns.tolist()
    target_col = st.selectbox("Select target column (label)", options=cols, index=len(cols)-1 if len(cols)>0 else 0)
    id_cols = st.multiselect("Columns to drop (IDs / non-features)", options=cols, default=[])

    # Small EDA
    if st.checkbox("Show missing values summary"):
        miss = df.isnull().sum()
        st.dataframe(miss[miss>0].sort_values(ascending=False))

    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = [c for c in df.columns if c not in numeric_cols and c != target_col]

    st.subheader("3) Preprocessing options")
    impute_strategy = st.selectbox("Numeric imputation strategy", options=["mean","median","most_frequent","constant"], index=0)
    fill_constant = None
    if impute_strategy == "constant":
        fill_constant = st.text_input("Constant value for imputation (numeric)", value="0")

    encode_categoricals = st.checkbox("Label encode categorical columns", value=True)
    scale_features = st.checkbox("Scale numeric features (StandardScaler)", value=True)

    test_size = st.slider("Test set size (%)", min_value=5, max_value=50, value=20, step=5)
    random_state = st.number_input("Random state (seed)", min_value=0, value=42, step=1)

    st.subheader("4) Model selection")
    model_name = st.selectbox("Select model", options=["RandomForest", "XGBoost", "GradientBoosting"])
    n_estimators = st.number_input("n_estimators", min_value=10, max_value=1000, value=100, step=10)
    max_depth = st.number_input("max_depth (0 = None)", min_value=0, max_value=100, value=0, step=1)
    if max_depth == 0:
        max_depth = None

    # Train button
    if st.button("Run training"):
        with st.spinner("Preprocessing and training..."):
            # Prepare dataframe
            X = df.drop(columns=[target_col] + id_cols, errors='ignore')
            y = df[target_col]

            # Simple imputation for numeric
            num_cols = X.select_dtypes(include=np.number).columns.tolist()
            cat_cols = [c for c in X.columns if c not in num_cols]

            if num_cols:
                if impute_strategy == "constant":
                    imp_num = SimpleImputer(strategy="constant", fill_value=float(fill_constant) if fill_constant is not None and fill_constant!='' else 0.0)
                else:
                    imp_num = SimpleImputer(strategy=impute_strategy)
                X[num_cols] = imp_num.fit_transform(X[num_cols])

            # For categoricals: fillna with 'missing' then encode if requested
            if cat_cols:
                imp_cat = SimpleImputer(strategy="constant", fill_value="__missing__")
                X[cat_cols] = imp_cat.fit_transform(X[cat_cols])

                if encode_categoricals:
                    enc_maps = {}
                    for c in cat_cols:
                        X[c], enc = safe_label_encode_series(X[c])
                        enc_maps[c] = enc

            # Encode target if needed
            target_is_numeric = pd.api.types.is_numeric_dtype(y)
            if not target_is_numeric:
                y_encoded, target_encoder = safe_label_encode_series(y)
            else:
                y_encoded = y.values
                target_encoder = None

            # Scaling
            if scale_features and num_cols:
                scaler = StandardScaler()
                X[num_cols] = scaler.fit_transform(X[num_cols])
            else:
                scaler = None

            # Train-test split
            X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=test_size/100.0, random_state=int(random_state), stratify=y_encoded if len(np.unique(y_encoded))>1 else None)

            # Model selection
            if model_name == "RandomForest":
                model = RandomForestClassifier(n_estimators=int(n_estimators), max_depth=max_depth, random_state=int(random_state))
            elif model_name == "XGBoost":
                model = xgb.XGBClassifier(n_estimators=int(n_estimators), max_depth=max_depth if max_depth else 6, use_label_encoder=False, eval_metric='mlogloss', random_state=int(random_state))
            else:
                model = GradientBoostingClassifier(n_estimators=int(n_estimators), max_depth=max_depth, random_state=int(random_state))

            # Fit
            model.fit(X_train, y_train)

            # Predict & metrics
            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            st.success(f"Training complete — Test accuracy: {acc:.4f}")

            # Classification report
            st.subheader("Evaluation")
            st.write("Accuracy:", acc)
            st.text("Classification report:")
            st.text(classification_report(y_test, y_pred))

            # Confusion matrix
            labels = np.unique(y_encoded)
            cm = confusion_matrix(y_test, y_pred, labels=labels)
            fig_cm = draw_confusion_matrix(cm, labels.astype(str))
            st.pyplot(fig_cm)

            # ROC AUC (only for binary or when proba available)
            try:
                if len(labels) == 2:
                    if hasattr(model, "predict_proba"):
                        probs = model.predict_proba(X_test)[:,1]
                    elif hasattr(model, "decision_function"):
                        probs = model.decision_function(X_test)
                    else:
                        probs = None

                    if probs is not None:
                        auc = roc_auc_score(y_test, probs)
                        fpr, tpr, _ = roc_curve(y_test, probs)
                        st.write(f"ROC AUC: {auc:.4f}")
                        fig_roc, ax = plt.subplots()
                        ax.plot(fpr, tpr)
                        ax.plot([0,1],[0,1],'--')
                        ax.set_xlabel("False Positive Rate")
                        ax.set_ylabel("True Positive Rate")
                        ax.set_title("ROC Curve")
                        st.pyplot(fig_roc)
            except Exception as e:
                st.write("ROC AUC not available:", e)

            # Feature importance (if available)
            st.subheader("Feature importance (if available)")
            try:
                if hasattr(model, "feature_importances_"):
                    fi = model.feature_importances_
                    fi_df = pd.DataFrame({"feature": X.columns, "importance": fi}).sort_values("importance", ascending=False).head(30)
                    st.dataframe(fi_df)
                    fig_fi, ax = plt.subplots(figsize=(6, min(6, 0.3*len(fi_df))))
                    sns.barplot(x="importance", y="feature", data=fi_df, ax=ax)
                    st.pyplot(fig_fi)
                else:
                    st.write("Model does not provide feature importances.")
            except Exception as e:
                st.write("Could not compute feature importances:", e)

            # Provide model download
            st.subheader("Download trained model")
            model_bytes = download_model_bytes(model)
            st.download_button(
                label="Download model (.pkl)",
                data=model_bytes,
                file_name=f"trained_model_{model_name}.pkl",
                mime="application/octet-stream"
            )

            # Optionally save preprocessing objects (scaler, encoders) together
            st.write("You can save preprocessing objects (scaler, encoders) separately if needed.")
            if st.checkbox("Save scaler & encoders to disk (as joblib)"):
                meta = {
                    "scaler": scaler,
                    "target_encoder": target_encoder,
                }
                bio2 = BytesIO()
                joblib.dump(meta, bio2)
                bio2.seek(0)
                st.download_button("Download preprocessors (.pkl)", data=bio2, file_name="preprocessors.pkl")

    # End of 'if run training'
    st.markdown("---")
    st.caption("App created from your notebook -> reorganized into a Streamlit flow. Adjust preprocessing and modeling choices to match your dataset domain and label types.")
