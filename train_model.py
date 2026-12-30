import re
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def preprocess_text(text: str) -> str:
    """Basic text preprocessing: lowercase and remove extra whitespace."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main():
    # 1. Load dataset
    df = pd.read_csv("dataset.csv")
    df = df.dropna(subset=["text", "label"])

    # 2. Preprocess text
    df["clean_text"] = df["text"].apply(preprocess_text)

    X = df["clean_text"]
    y = df["label"]

    print(f"Total samples loaded: {len(df)}")
    print("\nSamples per category:")
    print(y.value_counts())

    # 3. Split into training (80%) and testing (20%) sets
    # stratify=y ensures each category is proportionally represented in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 4. Build ML Pipeline: TF-IDF Vectorizer + Balanced Logistic Regression
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ))
    ])

    # 5. Train the model
    pipeline.fit(X_train, y_train)

    # 6. Evaluate on the unseen test set
    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\nModel Accuracy on Test Set: {accuracy * 100:.2f}%\n")
    print("Classification Report (Precision, Recall, F1-Score):")
    print(classification_report(y_test, y_pred, zero_division=0))

    labels = sorted(y.unique())
    print("Confusion Matrix (rows = actual, columns = predicted):")
    print(f"Labels: {labels}")
    print(confusion_matrix(y_test, y_pred, labels=labels))

    # 7. Save the trained pipeline using Joblib
    model_filename = "sales_enquiry_model.joblib"
    joblib.dump(pipeline, model_filename)
    print(f"\nTrained model saved successfully to '{model_filename}'.")

    # 8. Quick check on unseen example sentences across categories
    sample_sentences = [
        "Could you share the latest price of this smartphone?",
        "Does this laptop come with a one-year warranty?",
        "I need to purchase 25 units for my office.",
        "Are there any special offers for business customers?",
        "Can you ship this product to Madurai?",
        "Hey, do you have this denim jacket in M size?",
        "How do I return a damaged item and get a refund?",
        "Do you accept Cash on Delivery or UPI?",
        "Where is my order right now? Please share the tracking link."
    ]
    print("\n--- Testing on Unseen Sentences ---")
    for sentence in sample_sentences:
        cleaned = preprocess_text(sentence)
        prediction = pipeline.predict([cleaned])[0]
        print(f"Input: \"{sentence}\"\n  -> Predicted: {prediction}\n")


if __name__ == "__main__":
    main()