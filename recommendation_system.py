import nltk
import string
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download stopwords
nltk.download('stopwords')

# Movie documents
documents = [
    "Interstellar is a science fiction movie about space exploration and survival.",
    "Titanic is a romantic movie about love and tragedy on a ship.",
    "Avengers is a superhero action movie with Iron Man and Captain America.",
    "The Conjuring is a horror movie involving supernatural events.",
    "Finding Nemo is an animated movie about a fish searching for his son.",
    "Inception is a science fiction thriller about dreams and the subconscious mind.",
    "John Wick is an action movie about revenge and assassins.",
    "Frozen is an animated musical movie about two sisters and magical powers.",
    "The Notebook is a romantic drama movie about love and relationships.",
    "Gravity is a space survival science fiction movie."
]

# Preprocessing
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

processed_docs = [preprocess(doc) for doc in documents]

print("PROCESSED DOCUMENTS:\\n")

for doc in processed_docs:
    print(doc)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(processed_docs)

# User query
query = "space science movie"

processed_query = preprocess(query)

query_vector = vectorizer.transform([processed_query])

# Cosine similarity
similarities = cosine_similarity(query_vector, tfidf_matrix)

# Ranking
ranked_docs = similarities[0].argsort()[::-1]

print("\\nRECOMMENDED MOVIES:\\n")

for i in ranked_docs:
    print(documents[i])
    print("Score:", similarities[0][i])
    print()

# Evaluation
relevant_retrieved = 2
total_retrieved = 3
total_relevant = 2

precision = relevant_retrieved / total_retrieved
recall = relevant_retrieved / total_relevant
f_measure = 2 * precision * recall / (precision + recall)

print("EVALUATION METRICS:\\n")
print("Precision =", precision)
print("Recall =", recall)
print("F-Measure =", f_measure)
