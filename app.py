import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
import nltk
import json
import matplotlib.pyplot as plt
import seaborn as sns
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# --- App Configuration ---
st.set_page_config(
    page_title="Fake News Detector",
    layout="wide"
)

# --- Caching Functions ---

@st.cache_data
def load_metrics(metrics_path):
    """Loads model performance metrics from a JSON file."""
    try:
        with open(metrics_path, 'r') as f:
            metrics = json.load(f)
        return metrics
    except FileNotFoundError:
        st.warning(f"Metrics file not found at '{metrics_path}'. Please run the training notebooks.")
        return {}
    except json.JSONDecodeError:
        st.warning("Error decoding metrics JSON file. Ensure it's a valid JSON.")
        return {}

@st.cache_resource
def load_model_and_vectorizer(model_path, vectorizer_path):
    """Loads a model and vectorizer from the specified paths."""
    try:
        model = joblib.load(model_path)
        vectorizer = joblib.load(vectorizer_path)
        return model, vectorizer
    except FileNotFoundError as e:
        st.error(f"Error loading model/vectorizer: {e}. Please ensure the relevant training notebook has been run.")
        return None, None
    except Exception as e:
        st.error(f"An unexpected error occurred while loading files: {e}")
        return None, None

# --- Preprocessing Function ---

def preprocess_text(text):
    """Applies text preprocessing steps."""
    try:
        stop_words = stopwords.words('english')
        lemmatizer = WordNetLemmatizer()
    except LookupError:
        with st.spinner("Downloading NLTK resources..."):
            nltk.download('stopwords')
            nltk.download('wordnet')
        stop_words = stopwords.words('english')
        lemmatizer = WordNetLemmatizer()

    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'http\S+|www\S+|@\S+', '', text)
    text = re.sub(r'\d+', '', text)
    text = ''.join([char for char in text if char.isalnum() or char.isspace()])
    text = ' '.join([word for word in text.split() if word not in stop_words])
    text = ' '.join([lemmatizer.lemmatize(word) for word in text.split()])
    return text

# --- Page 1: Fake News Detector ---

def detector_page():
    st.title("Fake News Detector")

    metrics_data = load_metrics('model_metrics.json')
    best_model_name = ""
    if metrics_data:
        df_metrics = pd.DataFrame(metrics_data).T
        # Find the model with the highest F1-score
        best_model_name = df_metrics['f1'].idxmax()

    model_options = [
        "Random Forest", 
        "Logistic Regression", 
        "Support Vector Machine", 
        "K-Nearest Neighbors", 
        "Multinomial Naive Bayes"
    ]
    
    # Create labels with "Best Model" tag
    display_options = []
    for model_name in model_options:
        if model_name == best_model_name:
            display_options.append(f"{model_name} (Best Model)")
        else:
            display_options.append(model_name)

    # Find the default index for the best model
    try:
        default_index = display_options.index(f"{best_model_name} (Best Model)")
    except ValueError:
        default_index = 0

    model_choice_display = st.selectbox("Select Model", display_options, index=default_index)
    
    # Get the actual model name from the display name
    model_choice = model_choice_display.replace(" (Best Model)", "")

    # Map model choice to file paths
    path_map = {
        "Random Forest": ("random_forest", "rf"),
        "Logistic Regression": ("logistic_regression", "lr"),
        "Support Vector Machine": ("support_vector_machine", "svm"),
        "K-Nearest Neighbors": ("k_nearest_neighbour", "knn"),
        "Multinomial Naive Bayes": ("multinomial_naive_bayes", "mnb")
    }
    
    model_name, short_name = path_map[model_choice]
    model_path = f'models/{model_name}.joblib'
    vectorizer_path = f'vectorizers/tfidf_vectorizer_{short_name}.joblib'

    model, vectorizer = load_model_and_vectorizer(model_path, vectorizer_path)

    if model and vectorizer:
        st.subheader("Enter News Text to Classify")
        news_text = st.text_area("Enter the news article text below:", height=200)

        if st.button("Classify"):
            if news_text:
                with st.spinner("Classifying..."):
                    preprocessed_text = preprocess_text(news_text)
                    vectorized_text = vectorizer.transform([preprocessed_text])
                    prediction = model.predict(vectorized_text)[0]
                    
                    try:
                        proba = model.predict_proba(vectorized_text)[0]
                    except AttributeError:
                        proba = None

                st.subheader("Prediction Result")
                if prediction == 1:
                    st.error("This news is likely FAKE.")
                else:
                    st.success("This news is likely REAL.")

                if proba is not None:
                    st.write("Prediction Confidence:")
                    st.write(f"Fake: {proba[1]*100:.2f}%")
                    st.write(f"Real: {proba[0]*100:.2f}%")
            else:
                st.warning("Please enter some text to classify.")
    else:
        st.stop()

# --- Page 2: Model Comparison ---

def comparison_page():
    st.title("Model Performance Comparison")
    
    metrics_data = load_metrics('model_metrics.json')

    if not metrics_data:
        st.info("Run the training notebooks to generate model metrics.")
        st.stop()

    # --- Performance Metrics Table ---
    st.header("Performance Metrics")
    df_metrics = pd.DataFrame(metrics_data).T
    df_metrics = df_metrics[['accuracy', 'precision', 'recall', 'f1']]
    df_metrics.index.name = "Model"
    st.dataframe(df_metrics.style.format("{:.4f}").highlight_max(axis=0, color='lightgreen'))

    # --- Visual Comparison Section ---
    st.header("Visual Comparison")
    
    # Melt the DataFrame for easier plotting with Seaborn/Matplotlib
    df_melted = df_metrics.reset_index().melt(id_vars='Model', var_name='Metric', value_name='Score')

    # Bar chart for all metrics
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.barplot(data=df_melted, x='Model', y='Score', hue='Metric', ax=ax)
    ax.set_title('Model Performance Metrics', fontsize=16)
    ax.set_xlabel('Model', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_ylim(0, 1.05)
    plt.xticks(rotation=45, ha='right')
    plt.legend(title='Metric')
    plt.tight_layout()
    st.pyplot(fig)

    # --- Confusion Matrix Section ---
    st.header("Confusion Matrices")
    st.markdown("A confusion matrix shows the number of correct and incorrect predictions for each class.")

    # Get the list of models that have confusion matrix data
    models_with_cm = [model for model, data in metrics_data.items() if 'confusion_matrix' in data]
    
    if models_with_cm:
        # Create columns for layout
        cols = st.columns(len(models_with_cm))

        for i, model_name in enumerate(models_with_cm):
            with cols[i]:
                st.subheader(model_name)
                cm = np.array(metrics_data[model_name]['confusion_matrix'])
                
                fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm,
                            xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'])
                ax_cm.set_xlabel('Predicted')
                ax_cm.set_ylabel('Actual')
                ax_cm.set_title('Confusion Matrix')
                st.pyplot(fig_cm)
    else:
        st.info("No confusion matrix data found in metrics file.")


    # --- Interpretation Section ---
    st.header("Metrics")
    st.markdown("""
    - **Accuracy**: The percentage of correct predictions overall. A good starting point, but can be misleading for imbalanced datasets.
    - **Precision**: Answers the question: "Of all the news we predicted as 'Fake', how many were actually 'Fake'?" High precision means a low false positive rate.
    - **Recall**: Answers the question: "Of all the actual 'Fake' news, how many did we correctly identify?" High recall means a low false negative rate.
    - **F1-Score**: The harmonic mean of Precision and Recall. It provides a single score that balances both concerns, making it a great overall measure.
    - **Confusion Matrix**:
        - **Top-Left (True Negative)**: Correctly predicted 'Real' news.
        - **Top-Right (False Positive)**: Incorrectly predicted 'Fake' news (was actually 'Real').
        - **Bottom-Left (False Negative)**: Incorrectly predicted 'Real' news (was actually 'Fake').
        - **Bottom-Right (True Positive)**: Correctly predicted 'Fake' news.
    """)

# --- Main App Navigation ---

def main():
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Fake News Detector", "Model Comparison"])

    if page == "Fake News Detector":
        detector_page()
    elif page == "Model Comparison":
        comparison_page()

if __name__ == "__main__":
    main()