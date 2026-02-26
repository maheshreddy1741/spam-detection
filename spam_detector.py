
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report, confusion_matrix
import joblib
from wordcloud import WordCloud
import re
import string
import nltk
from nltk.corpus import stopwords

# Download NLTK data (if not already present)
nltk.download('stopwords')
nltk.download('punkt')

def load_data(filepath):
    """
    Load the dataset. Tries different encodings.
    """
    try:
        df = pd.read_csv(filepath, encoding='latin-1') # Common for spam datasets
    except UnicodeDecodeError:
        try:
            df = pd.read_csv(filepath, encoding='utf-8')
        except:
             df = pd.read_csv(filepath, encoding='windows-1252')
            
    # The dataset might have different column names. We need 'text' and 'label'
    # Checking for common column names in spam datasets
    if 'v1' in df.columns and 'v2' in df.columns:
        df = df.rename(columns={'v1': 'label', 'v2': 'text'})
    elif 'Category' in df.columns and 'Message' in df.columns:
        df = df.rename(columns={'Category': 'label', 'Message': 'text'})
        
    # Keep only necessary columns
    df = df[['text', 'label']]
    
    # Map labels to binary (spam=1, ham=0)
    df['label_num'] = df['label'].map({'spam': 1, 'ham': 0})
    
    return df

def preprocess_text(text):
    """
    Clean and preprocess text.
    """
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', '', text)
    text = re.sub(r'\w*\d\w*', '', text)
    
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

def perform_eda(df):
    """
    Perform Exploratory Data Analysis and save plots.
    """
    # Class Distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(x='label', data=df)
    plt.title('Class Distribution (Spam vs Ham)')
    plt.savefig('class_distribution.png')
    plt.close()
    
    # WordClouds
    spam_text = " ".join(df[df['label'] == 'spam']['text'])
    ham_text = " ".join(df[df['label'] == 'ham']['text'])
    
    # Spam WordCloud
    wc_spam = WordCloud(width=800, height=400, background_color='black', colormap='Reds').generate(spam_text)
    plt.figure(figsize=(10, 5))
    plt.imshow(wc_spam, interpolation='bilinear')
    plt.axis('off')
    plt.title('Spam WordCloud')
    plt.savefig('spam_wordcloud.png')
    plt.close()
    
    # Ham WordCloud
    wc_ham = WordCloud(width=800, height=400, background_color='white', colormap='Greens').generate(ham_text)
    plt.figure(figsize=(10, 5))
    plt.imshow(wc_ham, interpolation='bilinear')
    plt.axis('off')
    plt.title('Ham WordCloud')
    plt.savefig('ham_wordcloud.png')
    plt.close()
    
    print("EDA plots saved as 'class_distribution.png', 'spam_wordcloud.png', and 'ham_wordcloud.png'.")

def train_and_evaluate(df):
    """
    Train and evaluate multiple models.
    """
    X = df['text']
    y = df['label_num']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Feature Extraction (TF-IDF)
    tfidf = TfidfVectorizer(max_features=3000)
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)
    
    # Models to train
    models = {
        'Naive Bayes': MultinomialNB(),
        'SVM': SVC(kernel='linear', probability=True),
        'Logistic Regression': LogisticRegression()
    }
    
    best_model = None
    best_accuracy = 0
    best_model_name = ""
    
    results = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train_tfidf, y_train)
        y_pred = model.predict(X_test_tfidf)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        
        results[name] = {'Accuracy': accuracy, 'Precision': precision, 'Recall': recall}
        
        print(f"{name} Performance:")
        print(f"Accuracy: {accuracy:.4f}")
        print(classification_report(y_test, y_pred))
        
        # Save confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix - {name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.savefig(f'confusion_matrix_{name.replace(" ", "_")}.png')
        plt.close()

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model
            best_model_name = name
            
    print("\n" + "="*30)
    print("Model Comparison:")
    comparison_df = pd.DataFrame(results).T
    print(comparison_df)
    print("="*30)
    
    print(f"\nBest Model: {best_model_name} with Accuracy: {best_accuracy:.4f}")
    
    # Save best model and vectorizer
    joblib.dump(best_model, 'spam_model.pkl')
    joblib.dump(tfidf, 'vectorizer.pkl')
    print("Best model and vectorizer saved.")
    
    return best_model, tfidf

def predict_message(message, model, vectorizer):
    """
    Predict if a message is spam or not.
    """
    processed_message = preprocess_text(message)
    vectorized_message = vectorizer.transform([processed_message])
    prediction = model.predict(vectorized_message)[0]
    probability = model.predict_proba(vectorized_message)[0]
    
    label = "SPAM" if prediction == 1 else "HAM (Not Spam)"
    confidence = probability[prediction]
    
    return label, confidence

if __name__ == "__main__":
    print("Loading data...")
    try:
        df = load_data('spam.csv')
        print(f"Data loaded. Shape: {df.shape}")
        
        print("Preprocessing text...")
        df['text'] = df['text'].apply(preprocess_text)
        
        print("Performing EDA...")
        perform_eda(df)
        
        print("Training models...")
        best_model, vectorizer = train_and_evaluate(df)
        
        print("\n" + "="*30)
        print("Interactive Prediction Mode")
        print("Type 'exit' to quit.")
        print("="*30)
        
        while True:
            user_input = input("\nEnter email text to classify: ")
            if user_input.lower() == 'exit':
                break
            
            label, conf = predict_message(user_input, best_model, vectorizer)
            print(f"Prediction: {label}")
            print(f"Confidence: {conf:.2%}")
            
    except FileNotFoundError:
        print("Error: 'spam.csv' not found. Please ensure the dataset is downloaded properly.")
    except Exception as e:
        print(f"An error occurred: {e}")
