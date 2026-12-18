import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from nltk.stem.snowball import SnowballStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()
app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
FAQ_FILE = BASE_DIR / "data" / "faqs.json"
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.16"))
MAX_QUESTION_LENGTH = 500

# Lightweight text preprocessing: no NLTK corpus download is required.
stemmer = SnowballStemmer("english")
STOP_WORDS = {
    "a", "an", "the", "is", "are", "am", "was", "were", "be", "been",
    "being", "to", "of", "for", "in", "on", "at", "by", "with", "and",
    "or", "but", "do", "does", "did", "can", "could", "would", "should",
    "i", "we", "you", "they", "he", "she", "it", "my", "our", "your",
    "me", "us", "this", "that", "these", "those", "please", "tell"
}


def preprocess(text):
    """Lowercase, tokenize, remove stop words and stem words."""
    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    useful_tokens = [word for word in tokens if word not in STOP_WORDS]
    return " ".join(stemmer.stem(word) for word in useful_tokens)


def load_faqs():
    with FAQ_FILE.open("r", encoding="utf-8") as file:
        items = json.load(file)
    # Each FAQ may include alternate ways a user could ask the same question.
    documents = []
    for item in items:
        question_text = " ".join([item["question"]] + item.get("variations", []))
        documents.append(preprocess(question_text))
    return items, documents


FAQS, FAQ_DOCUMENTS = load_faqs()
vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
FAQ_MATRIX = vectorizer.fit_transform(FAQ_DOCUMENTS)


def find_best_answer(user_question):
    cleaned_question = preprocess(user_question)
    if not cleaned_question.strip():
        return None, 0.0

    question_vector = vectorizer.transform([cleaned_question])
    scores = cosine_similarity(question_vector, FAQ_MATRIX).flatten()
    best_index = int(scores.argmax())
    best_score = float(scores[best_index])

    if best_score < CONFIDENCE_THRESHOLD:
        return None, best_score
    return FAQS[best_index], best_score


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/api/chat")
def chat():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()

    if not question:
        return jsonify(error="Please type a question."), 400
    if len(question) > MAX_QUESTION_LENGTH:
        return jsonify(error=f"Please keep your question under {MAX_QUESTION_LENGTH} characters."), 400

    faq, confidence = find_best_answer(question)
    if faq is None:
        return jsonify(
            answer="Sorry, I couldn't find a close match in my FAQs. Try rephrasing your question or contact the college helpdesk.",
            matchedQuestion=None,
            confidence=round(confidence, 3),
            matched=False
        )

    return jsonify(
        answer=faq["answer"],
        matchedQuestion=faq["question"],
        category=faq.get("category", "General"),
        confidence=round(confidence, 3),
        matched=True
    )


@app.get("/api/faqs")
def list_faqs():
    """Return FAQ questions only, for the sample-question panel."""
    return jsonify([
        {"question": faq["question"], "category": faq.get("category", "General")}
        for faq in FAQS
    ])


@app.get("/health")
def health():
    return jsonify(status="ok", faq_count=len(FAQS))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", "5000")), debug=True)
