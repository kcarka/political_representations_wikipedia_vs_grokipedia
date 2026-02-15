import json
import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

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


def plot_divergence_entity(gs_divergence, tfidf_divergence, entity="Article"):
    
    # Plot divergence distribution
    plt.figure(figsize=(10, 4))

    plt.hist(gs_divergence, bins=40, alpha=0.6, label="G&S divergence", color='red')
    plt.hist(tfidf_divergence, bins=40, alpha=0.6, label="TF-IDF divergence", color='green')

    plt.xlabel("Absolute bias divergence |Wikipedia - Grokipedia|")
    plt.ylabel(f"Number of {entity}s")
    plt.title(f"Bias divergence at {entity} level")
    plt.legend()
    plt.show()


    # Scatter plot
    x = np.arange(len(gs_divergence))
    plt.figure(figsize=(10, 4))
    plt.scatter(x, gs_divergence , alpha=0.6)
    plt.scatter(x, tfidf_divergence , alpha=0.6)
    plt.axhline(0)
    plt.xlabel(f"Number of {entity}s")
    plt.ylabel("Ideology score")
    plt.title(f"Distribution of Political Ideologies across {entity}s")
    plt.legend()
    plt.show()

    return

def plot_divergence_all_levels(divergences):
    """
    Docstring for plot_divergence_all_levels
    
    :param divergences: Dictionnary with the following attributes:
        divergences = {
            "corpus": {"gs": [...], "tfidf": [...]},
            "article": {"gs": [...], "tfidf": [...]},
            "paragraph": {"gs": [...], "tfidf": [...]},
            "sentence": {"gs": [...], "tfidf": [...]},
        }

    """
    levels = ["corpus", "article", "paragraph", "sentence"]
    means_gs = [np.mean(divergences[l]["gs"]) for l in levels]
    means_tfidf = [np.mean(divergences[l]["tfidf"]) for l in levels]

    plt.figure(figsize=(8,5))
    plt.plot(levels, means_gs, marker="o", label="G&S")
    plt.plot(levels, means_tfidf, marker="o", label="TF-IDF")
    plt.ylabel("Mean absolute divergence")
    plt.title("Bias divergence across textual levels")
    plt.legend()
    plt.show()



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
        print(f"Processing article {idx}: {article_name}")
        i+= 1

        wiki_paragraph = platforms.get("wikipedia")
        groki_paragraph = platforms.get("grokipedia")
            
        wiki_corpus.append("".join(wiki_paragraph))
        groki_corpus.append("".join(groki_paragraph))
        #article_names.append(article_name)
    print("Nb preprocessing article: ", i)

    # Process matched pairs
    divergences = {
        "corpus": {"gs": [], "tfidf": []},
        "article": {"gs": [], "tfidf": []},
        "paragraph": {"gs": [], "tfidf": []},
        "sentence": {"gs": [], "tfidf": []},
    }

    reference_corpus = wiki_corpus + groki_corpus
    vectorizer = fit_tfidf_vectorizer(reference_corpus, df_congress["phrase"].tolist())

    ideologies = df_congress["ideologies"].tolist()

    # --- Compute divergences ---
    # Corpus-level divvergences
    wiki_corpus_content = ''.join(wiki_corpus)
    groki_corpus_content = ''.join(groki_corpus)
    df__wiki_corpus = preprocessing_entity(wiki_corpus_content, df_congress)
    gs_wiki_score_corpus = estimate_ideology_entity(df__wiki_corpus)
    df__groki_corpus = preprocessing_entity(groki_corpus_content, df_congress)
    gs_groki_score_corpus = estimate_ideology_entity(df__groki_corpus)

    tfidf_wiki_score_corpus = estimate_tfidf_entities([wiki_corpus_content], ideologies, vectorizer)
    tfidf_groki_score_corpus = estimate_tfidf_entities([groki_corpus_content], ideologies, vectorizer)
    
    divergences["corpus"]["gs"].append(bias_abs_divergence_score(gs_wiki_score_corpus, gs_groki_score_corpus))
    divergences["corpus"]["tfidf"].append(bias_abs_divergence_score(tfidf_wiki_score_corpus, tfidf_groki_score_corpus))

    # Article-, Paragraph-, Sentence-level divergences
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
            gs_wiki_score_article = estimate_ideology_entity(df_wiki_article) 
            gs_groki_score_article = estimate_ideology_entity(df_groki_article)
            tfidf_wiki_score_article = estimate_tfidf_entities(wiki_article, ideologies, vectorizer )
            tfidf_groki_score_article = estimate_tfidf_entities(groki_article, ideologies, vectorizer )

            # Paragraph-level bias - Mean
            gs_wiki_score_paragraph = []
            gs_groki_score_paragraph = []
            for j in range(len(wiki_paragraph)):
                df_wiki_paragraph = preprocessing_entity(wiki_paragraph[j], df_congress)
                gs_wiki_score_paragraph.append(estimate_ideology_entity(df_wiki_paragraph))
            for j in range(len(groki_paragraph)):
                df_groki_paragraph = preprocessing_entity(groki_paragraph[j], df_congress)
                gs_groki_score_paragraph.append(estimate_ideology_entity(df_groki_paragraph))
            gs_wiki_paragraph = np.mean(gs_wiki_score_paragraph)
            gs_groki_paragraph = np.mean(gs_groki_score_paragraph)

            tfidf_wiki_paragraph = np.mean(estimate_tfidf_entities(wiki_paragraph, ideologies, vectorizer))
            tfidf_groki_paragraph = np.mean(estimate_tfidf_entities(groki_paragraph, ideologies, vectorizer))

            # Sentence-level bias - Mean
            gs_wiki_score_sentence = []
            gs_groki_score_sentence = []
            for j in range(len(wiki_sentence)):
                df_wiki_sentence = preprocessing_entity(wiki_sentence[j], df_congress)
                gs_wiki_score_sentence.append(estimate_ideology_entity(df_wiki_sentence))
            for j in range(len(groki_sentence)):
                df_groki_sentence = preprocessing_entity(groki_sentence[j], df_congress)
                gs_groki_score_sentence.append(estimate_ideology_entity(df_groki_sentence))
            gs_wiki_sentence = np.mean(gs_wiki_score_sentence)
            gs_groki_sentence = np.mean(gs_groki_score_sentence)

            tfidf_wiki_sentence = np.mean(estimate_tfidf_entities(wiki_sentence, ideologies, vectorizer))
            tfidf_groki_sentence = np.mean(estimate_tfidf_entities(groki_sentence, ideologies, vectorizer))


            divergences["article"]["gs"].append(bias_abs_divergence_score(gs_wiki_score_article, gs_groki_score_article))
            divergences["article"]["tfidf"].append(bias_abs_divergence_score(tfidf_wiki_score_article, tfidf_groki_score_article))

            divergences["paragraph"]["gs"].append(bias_abs_divergence_score(gs_wiki_paragraph, gs_groki_paragraph))
            divergences["paragraph"]["tfidf"].append(bias_abs_divergence_score(tfidf_wiki_paragraph, tfidf_groki_paragraph))

            divergences["sentence"]["gs"].append(bias_abs_divergence_score(gs_wiki_sentence, gs_groki_sentence))
            divergences["sentence"]["tfidf"].append(bias_abs_divergence_score(tfidf_wiki_sentence, tfidf_groki_sentence))
            print(f"Divergence computed for article {idx}: {article_name}")

    # Save divergences to JSON file
    output_file = BIAS_LOCALIZATION_DIR / "outputs" / "divergences.json"
    with open(output_file, 'w', encoding="utf-8") as f:
        json.dump(divergences, f, indent=2)
    print(f"Divergences saved to {output_file}")

    # Plot corpus-level divergence
    plot_divergence_entity(divergences["corpus"]["gs"], divergences["corpus"]["tfidf"], "Corpus")
    # Plot article-level divergence
    plot_divergence_entity(divergences["article"]["gs"], divergences["article"]["tfidf"])
    # Plot paragraph-level divergence
    plot_divergence_entity(divergences["paragraph"]["gs"], divergences["paragraph"]["tfidf"], "Paragraph")
    # Plot sentence-level divergence
    plot_divergence_entity(divergences["sentence"]["gs"], divergences["sentence"]["tfidf"], entity="Sentence")
    # Compare divergence for all levels
    plot_divergence_all_levels(divergences)


    return

if __name__ == "__main__":
    main()