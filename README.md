# TASK 2 — Chatbot for FAQs

A responsive FAQ chatbot built with Python, Flask and NLP. It preprocesses user questions, represents FAQ questions using TF-IDF, compares them using cosine similarity and returns the best matching answer.

## Features

- Simple chat interface for user interaction.
- Sample student-helpdesk FAQs grouped by category.
- Text preprocessing: lowercase conversion, tokenization, stop-word removal and stemming.
- TF-IDF vectorization with unigrams and bigrams.
- Cosine similarity to find the closest FAQ.
- Confidence threshold and a fallback response when no FAQ is sufficiently similar.
- JSON API, input validation and error handling.
- FAQ knowledge base stored separately in `data/faqs.json`.

## Technologies

- Python 3.9+
- Flask
- NLTK Snowball Stemmer
- scikit-learn (TF-IDF and cosine similarity)
- HTML, CSS and JavaScript

## Project structure

```text
task2_faq_chatbot/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── data/
│   └── faqs.json
├── templates/
│   └── index.html
└── static/
    ├── style.css
    └── script.js
```

## Setup and run (Windows)

1. Extract the ZIP and open the `task2_faq_chatbot` folder in VS Code.
2. Open the VS Code terminal.
3. Create a virtual environment:

```powershell
py -m venv .venv
```

4. Activate it:

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt:

```bat
.venv\Scripts\activate.bat
```

5. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

6. Run the application:

```bash
python app.py
```

7. Open this URL in your browser:

```text
http://127.0.0.1:5000
```

Stop the server with `Ctrl + C`.

## macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

## How the chatbot works

1. The user enters a question in the chat interface.
2. JavaScript sends the question as JSON to `POST /api/chat`.
3. Flask validates the question.
4. `preprocess()` converts text to lowercase, tokenizes it, removes common stop words and stems remaining words with NLTK's Snowball Stemmer.
5. `TfidfVectorizer` converts the prepared FAQ questions into numerical vectors. The user's question is transformed using the same vectorizer.
6. `cosine_similarity()` calculates similarity scores between the user's question and every FAQ.
7. The FAQ with the highest score is selected if it meets the configured confidence threshold.
8. Flask returns the answer as JSON and JavaScript displays it in the chat.

## API endpoint

`POST /api/chat`

Example request:

```json
{
  "question": "How do I see my attendance?"
}
```

Example response:

```json
{
  "answer": "Sign in to the official student portal...",
  "matchedQuestion": "How can I check my attendance?",
  "category": "Attendance",
  "confidence": 0.7,
  "matched": true
}
```

The exact confidence score depends on the question and the FAQ data.

## Add or edit FAQs

Open `data/faqs.json` and add another object:

```json
{
  "category": "Library",
  "question": "What are the library opening hours?",
  "variations": [
    "When does the library open?",
    "What time does the library close?"
  ],
  "answer": "Please check the official library notice for current opening hours."
}
```

Keep the JSON syntax valid. Restart the Flask application after changing the FAQ data so the knowledge base and TF-IDF matrix are rebuilt.

## Adjusting the matching threshold

The default threshold is `0.16`. To change it, create a `.env` file from `.env.example` and edit:

```text
CONFIDENCE_THRESHOLD=0.16
```

A higher threshold makes the bot more selective and may increase fallback responses. A lower threshold returns more matches but may accept less relevant questions. Tune it by testing representative questions.

## Limitations

- This is a retrieval-based FAQ chatbot, not a generative AI chatbot. It selects an answer already stored in the FAQ file.
- The included FAQs are sample student-helpdesk content. Replace or expand them for your chosen topic/product.
- TF-IDF and cosine similarity detect lexical similarity; they may not understand every synonym, spelling mistake or context.
- The confidence score is a similarity score, not a calibrated probability.
- The application does not connect to a live college database and cannot provide personalized account information.

## Academic task mapping

| Requirement from task | Implementation |
|---|---|
| Collect FAQs related to a topic | `data/faqs.json` |
| Preprocess text using NLP | `preprocess()` in `app.py`, using NLTK stemmer |
| Match user question to similar FAQ | TF-IDF and cosine similarity in `find_best_answer()` |
| Display best matching answer | `/api/chat` route and `static/script.js` |
| Simple chat UI | `templates/index.html` and `static/style.css` |
