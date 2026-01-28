from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import pickle

class MLTextClassifier:
    def __init__(self):
        # Create a pipeline: TF-IDF vectorizer + Naive Bayes classifier
        self.model = Pipeline([
            ('tfidf', TfidfVectorizer(lowercase=True, stop_words='english')),
            ('classifier', MultinomialNB())
        ])
        self.is_trained = False
    
    def train(self, texts, labels):
        """Train the classifier on texts and their labels"""
        print("Training the model...")
        self.model.fit(texts, labels)
        self.is_trained = True
        print("Training complete!")
    
    def classify(self, text):
        """Classify a single text"""
        if not self.is_trained:
            print("Model not trained yet!")
            return None
        
        prediction = self.model.predict([text])[0]
        confidence = max(self.model.predict_proba([text])[0])
        return prediction, confidence
    
    def save_model(self, filename):
        """Save trained model to file"""
        with open(filename, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"Model saved to {filename}")
    
    def load_model(self, filename):
        """Load trained model from file"""
        with open(filename, 'rb') as f:
            self.model = pickle.load(f)
        self.is_trained = True
        print(f"Model loaded from {filename}")

# Training data - sentiment analysis
training_texts = [
    # Positive examples
    "I love this product, it's amazing!",
    "This is the best day ever!",
    "I'm so happy right now",
    "Absolutely wonderful experience",
    "Great service and excellent quality",
    "This made me smile",
    
    # Negative examples
    "I hate this, it's awful",
    "Terrible experience, worst ever",
    "I'm so angry about this",
    "Horrible product, waste of money",
    "This is really bad",
    "I'm disappointed and frustrated",
    
    # Neutral examples
    "The weather is cloudy today",
    "I need to buy milk",
    "The car is red",
    "There are five apples",
    "I have a meeting at 3pm",
    "The book has 300 pages"
]

training_labels = [
    "positive", "positive", "positive", "positive", "positive", "positive",
    "negative", "negative", "negative", "negative", "negative", "negative",
    "neutral", "neutral", "neutral", "neutral", "neutral", "neutral"
]

# Create and train the classifier
if __name__ == "__main__":
    classifier = MLTextClassifier()
    
    # Train on sample data
    classifier.train(training_texts, training_labels)
    
    # Save the model
    classifier.save_model("sentiment_model.pkl")
    
    # Test examples
    print("\n--- Testing Classifier ---")
    test_messages = [
        "This is fantastic and I love it!",
        "This is terrible and I hate it",
        "I have a dog",
        "Best thing ever!",
        "Absolutely horrible"
    ]
    
    for message in test_messages:
        category, confidence = classifier.classify(message)
        print(f"Message: {message}")
        print(f"Category: {category} (Confidence: {confidence:.2%})\n")
    
    # Interactive mode
    print("\n--- Interactive Mode ---")
    while True:
        user_input = input("Enter text to classify (or 'quit' to exit): ")
        if user_input.lower() == "quit":
            break
        
        category, confidence = classifier.classify(user_input)
        print(f"Category: {category} (Confidence: {confidence:.2%})\n")
