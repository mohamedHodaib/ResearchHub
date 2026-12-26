# ResearchHub – Bilingual Academic Search Engine

ResearchHub is a bilingual Information Retrieval (IR) system designed to search academic abstracts in **Arabic and English** using traditional and semantic search techniques.

## Features

- Bilingual search for Arabic and English academic abstracts.
- Text preprocessing: tokenization, normalization, stop-word removal, and stemming.
- Inverted Index for efficient term-based retrieval.
- TF-IDF with unigrams and bigrams.
- Cosine Similarity for document ranking.
- Semantic Search using a multilingual Sentence Transformer.
- Search evaluation using Precision, Recall, and F1-score.
- Interactive web interface built with Streamlit.

## Search Methods

### 1. TF-IDF Search
Uses TF-IDF vectorization and cosine similarity to retrieve documents based on keyword relevance.

### 2. Semantic Search
Uses the pretrained model `paraphrase-multilingual-MiniLM-L12-v2` to retrieve documents based on semantic similarity.

## Dataset

The project uses the **ASCAT Arabic-English Scientific Translation Dataset**.

- 536 Arabic-English abstract pairs.
- 536 Arabic documents.
- 536 English documents.
- **1,072 total documents.**

Each Arabic abstract is paired with its corresponding English translation.

## Technologies

- Python
- Pandas
- NLTK
- Scikit-learn
- Sentence Transformers
- Streamlit
- Pytest

## Project Structure

```text
ResearchHub/
├── app.py
├── data/
│   ├── raw/
│   └── processed/
├── src/
│   ├── preprocessing.py
│   ├── inverted_index.py
│   ├── build_index.py
│   ├── tfidf_model.py
│   ├── search_engine.py
│   ├── semantic_search.py
│   └── evaluation.py
├── tests/
├── requirements.txt
└── README.md
```

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/mohamedHodaib/ResearchHub.git
cd ResearchHub
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

### 5. Run tests

```bash
python -m pytest -v
```

## Evaluation

The project evaluates both retrieval methods using manually prepared relevance judgments.

**Note:** The evaluation dataset is limited, and some queries have insufficient relevance judgments. Therefore, evaluation metrics should be interpreted within the scope of the available judgments.

## Limitations

- Search is performed separately for Arabic and English.
- Cross-lingual query translation is not currently supported.
- The dataset is relatively small and is intended for an academic project and demonstration.

## Future Improvements

- Expand the academic dataset.
- Improve relevance judgments and evaluation coverage.
- Add advanced query processing.
- Improve ranking and filtering capabilities.

---

**Developed as an Information Retrieval academic project.**
