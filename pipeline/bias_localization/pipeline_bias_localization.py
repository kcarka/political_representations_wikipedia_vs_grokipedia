import json
import os
from pathlib import Path
import numpy as np

from gentzkow_shapiro import preprocessing_entity, estimate_ideology_entity
from tf_idf_bias import estimate_tfidf_entities, fit_tfidf_vectorizer, plot_bias_by_entities
from lexical_stats_analysis import import_Congress_Record_vocabulary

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

# data/outputs/
ARTICLE_DIR = PROJECT_ROOT / "data" / "outputs"

# Nb Max Article pairs
MAX_PAIRS = 100


def bias_abs_divergence_score(wiki_bias, groki_bias):
    """
    Compute the divergence of bias between both platforms
    
    :param wiki_bias: Bias of the entity for Wikipedia
    :param groki_bias: Bias of the entity for Grokipedia

    :return divergence: Any
    divergence = 0 -> no divergence
    divergence >> 0 -> high divergence
    """
    if isinstance(wiki_bias, list) and isinstance(groki_bias, list):
        return np.mean([abs(w - g) for w, g in zip(wiki_bias, groki_bias)])
    return abs(wiki_bias - groki_bias)


def main(): 
    article_pairs = {}
    df_congress = import_Congress_Record_vocabulary()

    # Get all files
    files = sorted(ARTICLE_DIR.glob("*_spans_*.json"))

    # Group each file, extract the platform, the name and the index of the article to store it on a dictionnary of article pairs.
    for file in files:
        parts = file.stem.split("_spans_")
        if len(parts) == 2:
            platform_name = parts[0]
            idx_and_name = parts[1].rsplit("_", 1)
            if len(idx_and_name) == 2:
                idx_article, article_name = idx_and_name
                key = (idx_article, article_name)
                
                with open(file, 'r', encoding="utf-8") as f:
                    data = json.load(f)
                
                if key not in article_pairs:
                    article_pairs[key] = {}
                article_pairs[key][platform_name] = data  # Array of paragraphs
        else:
            print(f"File {file} not considered.")
            continue

    article_items = list(article_pairs.items())
    article_items = article_items[:MAX_PAIRS]

    # Corpus
    wiki_corpus = []
    groki_corpus = []
    i = 0
    for (idx, article_name), platforms in article_items:
        if len(platforms) == 2:
            print(f"Processing article {idx}: {article_name}")
            i+= 1

            wiki_paragraph = platforms.get("wikipedia")
            groki_paragraph = platforms.get("grokipedia")
            
            wiki_corpus.append("".join(wiki_paragraph))
            groki_corpus.append("".join(groki_paragraph))
    print("Nb preprocessing article: ", i)

    # Process matched pairs
    gs_divergence_articles = []
    tfidf_divergence_articles = []

    wiki_vectorizer = fit_tfidf_vectorizer(wiki_corpus, df_congress["phrase"].tolist())
    groki_vectorizer = fit_tfidf_vectorizer(groki_corpus, df_congress["phrase"].tolist())

    ideologies = df_congress["ideologies"].tolist()

    for (idx, article_name), platforms in article_items:
        if len(platforms) == 2:  # Both platforms present
            wiki_paragraph = platforms.get("wikipedia")
            groki_paragraph = platforms.get("grokipedia")

            # Cut for each level of the analysis
            # Article level
            wiki_article = "".join(wiki_paragraph)
            groki_article = "".join(groki_paragraph)
            # Paragraph level - already done
            # Sentence level
            wiki_sentence = [ s.strip() for s in wiki_article.split(".") if s.strip()]
            groki_sentence = [ s.strip() for s in groki_article.split(".") if s.strip()]

            # Preprocess the article for the G&S score
            df_wiki_article = preprocessing_entity(wiki_article, df_congress)
            df_groki_article = preprocessing_entity(groki_article, df_congress)
            
            # Bias for each level
            # Article-level bias - One value
            gs_wiki_score = estimate_ideology_entity(df_wiki_article) 
            gs_groki_score = estimate_ideology_entity(df_groki_article)
            tfidf_wiki_score = estimate_tfidf_entities(wiki_article, ideologies, wiki_vectorizer )
            tfidf_groki_score = estimate_tfidf_entities(groki_article, ideologies, groki_vectorizer )

            gs_divergence_articles.append(bias_abs_divergence_score(gs_wiki_score, gs_groki_score))
            tfidf_divergence_articles.append(bias_abs_divergence_score(tfidf_wiki_score, tfidf_groki_score))
    plot_bias_by_entities(gs_divergence_articles)
    plot_bias_by_entities(tfidf_divergence_articles)
    


    return

if __name__ == "__main__":
    main()