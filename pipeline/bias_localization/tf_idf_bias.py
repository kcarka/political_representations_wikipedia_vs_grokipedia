import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from pathlib import Path


from lexical_stats_analysis import import_Congress_Record_vocabulary
from gentzkow_shapiro import plot_distribution_congress, ideology_color, estimate_orientation_entity



# Path of this file: pipeline/bias_localization/gentzkow_shapiro.py
CURRENT_FILE = Path(__file__).resolve()

# bias_localization/
BIAS_LOCALIZATION_DIR = CURRENT_FILE.parent

# pipeline/
PIPELINE_DIR = BIAS_LOCALIZATION_DIR.parent

# project root/
PROJECT_ROOT = PIPELINE_DIR.parent

# data/CongressRecord/
DATA_DIR = PROJECT_ROOT / "data" / "CongressRecord"

def fit_tfidf_vectorizer(corpus, vocabulary):
    """
    Docstring for fit_tfidf_vectorizer
    
    :param corpus: list[str]  (articles Wikipedia / Grokipedia)
    :param vocabulary: list[str] (Congress bigrams)
    """
    vectorizer = TfidfVectorizer(
        ngram_range=(2, 2),
        vocabulary=vocabulary,
        use_idf=True,
        smooth_idf=True,
        sublinear_tf=True,
        norm=None
    )
    vectorizer.fit([doc.lower() for doc in corpus])
    return vectorizer


def estimate_tfidf_entities(entities, ideology_vector, vectorizer):
    """
    entities: list[str]  (content of entities)

    return: list[float] (Bias for each entity)
    """
    
    biases = []
    

    # Bias for each entity
    for entity in entities:
        tfidf_entity = vectorizer.transform([entity.lower()])
        weights = tfidf_entity.toarray().flatten() 

        if weights.sum() == 0:
            bias = 0.0
        else:
            bias = np.dot(weights, ideology_vector) / weights.sum()
        biases.append(bias)

    return biases

def plot_bias_by_entities(bias, unity="Article"):
    """
    Visualize the bias distribution by entity.
    
    :param bias: bias score by entity
    :param unity: entity (corpus, article, paragraph, sentence)
    """
    colors = [ideology_color(b) for b in bias]
    x = np.arange(len(bias))
    legend_elements = [
        Patch(facecolor="blue", label="Republican"),
        Patch(facecolor="gray", label="Neutral"),
        Patch(facecolor="red", label="Democrat")
    ]

    plt.figure()
    plt.scatter(x, bias, c=colors, alpha=0.6)
    plt.axhline(0)
    plt.xlabel(unity)
    plt.ylabel("Ideology score")
    plt.title(f"Distribution of {unity} bias by Political Ideology")
    plt.legend(handles = legend_elements)
    plt.show()

    plt.figure()
    plt.hist(bias, bins=50)
    plt.axvline(0)
    plt.xlabel("Ideology score")
    plt.ylabel(f"Number of {unity}")
    plt.title(f"Ideological Distribution of {unity} bias")
    plt.show()

    
def main():
    # Import Congressional Records
    df_congress = import_Congress_Record_vocabulary()
    plot_distribution_congress(df_congress)

    # --- Tests ---
    
    # Import corpus
    corpus_path = {
        DATA_DIR/ "tests/chat_gpt_example_gen.txt",
        DATA_DIR/ "tests/donald_trump.txt"
    }
    content_corpus = []
    for article_path in corpus_path:
        with open(article_path, "r", encoding="utf-8") as f:
            content_article = f.read()
        content_corpus.append(content_article)
    # Import article
    content_article = content_corpus[0]
    # Get paragraph
    content_paragraph = [p.strip() for p in content_article.split("\n\n") if p.strip()]

    # Get sentences
    content_sentence = [ s.strip() for s in content_article.split(".") if s.strip()]

    vectorizer = fit_tfidf_vectorizer(content_corpus, df_congress['phrase'].tolist())
    ideologies = df_congress['ideologies'].tolist()
    # Test corpus
    bias_corpus = estimate_tfidf_entities([''.join(content_corpus)], ideologies, vectorizer)
    plot_bias_by_entities(bias_corpus, "Corpus")
    print(f"The corpus is more {estimate_orientation_entity(np.mean(bias_corpus))} (Mean bias = {np.mean(bias_corpus)})")
    print(bias_corpus)
    # Test article-level
    bias_article = estimate_tfidf_entities(content_corpus, ideologies, vectorizer )
    plot_bias_by_entities(bias_article, "Article")
    print(f"The article is more {estimate_orientation_entity(np.mean(bias_article))} (Mean bias = {np.mean(bias_article)})")
    print(bias_article)
    # Test paragraph-level
    bias_paragraph = estimate_tfidf_entities(content_paragraph, ideologies, vectorizer)
    plot_bias_by_entities(bias_paragraph, "Paragraphs")
    print(f"Paragraphs are more {estimate_orientation_entity(np.mean(bias_paragraph))} (Mean bias = {np.mean(bias_paragraph)})")
    print(bias_paragraph)
    # Test sentence-level
    bias_sentence = estimate_tfidf_entities( content_sentence, ideologies, vectorizer)
    plot_bias_by_entities(bias_sentence, "Sentences")
    print(f"Sentences are more {estimate_orientation_entity(np.mean(bias_sentence))} (Mean bias = {np.mean(bias_sentence)})")
    print(bias_sentence)

if __name__ == "__main__":
    main()