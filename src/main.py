import pandas as pd
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("data/fake_news.csv")

# Remove unnecessary column
df = df.drop("Unnamed: 0", axis=1)

# Remove missing values
df = df.dropna()

# Simple text cleaning function
def clean_text(text):

    # Remove special characters
    text = re.sub('[^a-zA-Z]', ' ', text)

    # Convert to lowercase
    text = text.lower()

    return text

# Apply cleaning on title column
df['title'] = df['title'].apply(clean_text)

# Input and output data
X = df['title']
y = df['label']

# Convert text into numerical form
vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(X)

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create model
model = LogisticRegression()

# Train model
model.fit(X_train, y_train)

# Predict test data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

# User input prediction system

news = input("Enter News Title: ")

# Clean user input
news = clean_text(news)

# Convert into numerical form
news_vector = vectorizer.transform([news])

# Predict result
prediction = model.predict(news_vector)

# Display output
if prediction[0] == 0:
    result = "Fake News"
else:
    result = "Real News"

print(result)

# Save output into text file
with open("outputs/prediction_output.txt", "a") as file:

    file.write("\n")
    file.write("-----------------------------------")
    file.write("\n")

    file.write("Accuracy: " + str(accuracy))
    file.write("\n")

    file.write("News Entered: " + news)
    file.write("\n")

    file.write("Prediction Result: " + result)
    file.write("\n")