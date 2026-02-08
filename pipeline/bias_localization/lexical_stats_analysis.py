"""
Lexical analysis for the vocabulary extracted from the Congressional Records.
Observation:
- The Republican vocabulary size is smaller than the Democrat one.
- The Congressional Record seems to contains more Democrat bigrams, leading to a left-leaning bias and imbalanced vocabulary.
Hypothesis 1: The Republican bigrams are more dense, less various, more frequently used.
Hypothesis 2: The Democrat bigrams are more diverse, implying less repetition.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.stats import kurtosis, entropy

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

# Thresholds for Congressional Record
MEAN_COUNT_THS_CONGRESS = 2         # Repetition indicator: bigrams appear in several session.
MEDIAN_COUNT_THS_CONGRESS = 1       # More than half of the bigrams are used.
GINI_COUNT_THS_CONGRESS = 0.5       # The higher the Gini coefficient, the greater the inequality is (a few bigrams are used much more than all the others).  
KURTOSIS_CONGRESS = 3               # Skewed distribution: degree of tailedness in the distribution. 
TTR_CONGRESS = 0.05                 # Measure the variety of the vocabulary

def import_Congress_Record_vocabulary():

    extract_path = DATA_DIR /"phrase_partisanship"

    # Load the 5th last congress partisanship data
    congress_files = [extract_path / "partisan_phrases_114.txt", 
                      extract_path / "partisan_phrases_113.txt",
                      extract_path / "partisan_phrases_112.txt",
                      extract_path / "partisan_phrases_111.txt",
                      extract_path / "partisan_phrases_110.txt",
                      extract_path / "partisan_phrases_109.txt",
                      extract_path / "partisan_phrases_108.txt",
                      extract_path / "partisan_phrases_107.txt",
                      extract_path / "partisan_phrases_106.txt",
                      extract_path / "partisan_phrases_105.txt"]
    dataframes = [pd.read_csv(file, sep="|", header=0) for file in congress_files]
    data = {}
    i = -1
    for dataframe in dataframes:                                                                # For each congress session
        for phrase, partisanship in zip(dataframe["phrase"], dataframe["partisanship"]):        # For each bigram and partisanship score in the session
            if phrase not in data:
                data[phrase] = {
                    "phrase": phrase,
                    "rep_scores": [],
                    "dem_scores": [],
                    "neu_scores": [],
                    "scores":[]
                }
            if partisanship > 0:
                # Republican
                data[phrase]["rep_scores"].append(partisanship)
            elif partisanship < 0:
                # Democrat
                data[phrase]["dem_scores"].append(partisanship)
            else:
                # Neutral
                data[phrase]["neu_scores"].append(partisanship)
            data[phrase]["scores"].append(partisanship)
    
    # Create dataframe
    df = pd.DataFrame(list(data.values()))

    # Frequencies / Nb of repetitions
    df["count_rep"] = df["rep_scores"].apply(len)
    df["count_dem"] = df["dem_scores"].apply(len)
    df["count_neu"] = df["neu_scores"].apply(len)
    df["count_total"] = df["count_rep"] + df["count_dem"] + df["count_neu"]

    # Scores mean
    df["mean_rep"] = df["rep_scores"].apply(lambda x: np.mean(x) if x else 0)
    df["mean_dem"] = df["dem_scores"].apply(lambda x: np.mean(x) if x else 0)
    df["ideologies"] = df["scores"].apply(lambda x: np.mean(x) if x else 0)

    print(df.head())
    print("Number of bigrams in the vocabulary:", df.shape[0])

    return df


import numpy as np

def gini_economic(x):
    """
    Economic Gini coefficient.
    x: array-like of non-negative values (counts / frequencies)
    """
    x = np.array(x, dtype=float)
    if np.all(x == 0):
        return 0.0
    x = x[x > 0]
    x = np.sort(x)
    n = len(x)

    gini = (2 * np.sum((np.arange(1, n + 1)) * x)) / (n * np.sum(x)) - (n + 1) / n
    return gini

def plot_density_analysis(mean_val, median_val, gini_val, kurtosis_val, entropy_val, ttr_val, nb_bigrams, nb_bigrams_count, corpus_name="Republican vocabulary" ):
    
    test_mean = mean_val > MEAN_COUNT_THS_CONGRESS
    test_median = median_val > MEDIAN_COUNT_THS_CONGRESS
    test_kurtosis = kurtosis_val > KURTOSIS_CONGRESS
    test_gini = gini_val > GINI_COUNT_THS_CONGRESS
    test_entropy = entropy_val >  0.8*np.log(nb_bigrams_count)
    test_ttr = ttr_val < TTR_CONGRESS
    diag = {}
    diag['Mean'] = (
        "High → Bigrams appear in multiple congressional sessions, indicating strong repetition and temporal stability"
        if test_mean else
        "Low/Moderate → Most bigrams appear in only one or few sessions, suggesting limited repetition"
    )    
    diag['Median'] = (
        "High → More than half of the bigrams are reused across sessions, indicating a core stable vocabulary"
        if test_median else
        "Low/Moderate → The majority of bigrams are session-specific or rarely reused"
    )    
    diag['Gini'] = (
        "High (concentrated) → Strong inequality in bigram usage: a small subset of bigrams accounts for most occurrences"
        if test_gini else
        "Low/Moderate → Bigram usage is relatively evenly distributed across the vocabulary"
    )    
    diag['Kurtosis'] = (
        "High → Peaked and heavy-tailed distribution: a few dominant bigrams with many rare ones"
        if test_kurtosis else
        "Low/Moderate → Flatter distribution, no extreme dominance of specific bigrams"
    )
    diag['Entropy'] = (
        "High → High uncertainty in bigram selection, reflecting a rich and diverse vocabulary"
        if test_entropy else
        "Low/Moderate → Predictable bigram usage, indicating lexical redundancy"
    )    
    diag['TTR'] = (
        "Low → Low type-to-token ratio, strong repetition relative to vocabulary size"
        if test_ttr else
        "Moderate/High → Higher lexical variety relative to the number of occurrences"
    )    
    if test_gini and test_kurtosis and test_ttr:
        interpretation = f"{corpus_name} is dense and repetitive: a few bigrams dominate."
    elif test_entropy and not test_ttr:
        interpretation = f"{corpus_name} is relatively diverse and balanced."
    else:
        interpretation = f"{corpus_name} shows intermediate density/moderation."
    print(f"===== {corpus_name} =====")
    print(f"Nombre de bigrams: {nb_bigrams}")
    print("----- Statistiques -----")
    print(f"Mean count: {mean_val:.2f}             | {diag["Mean"]}")
    print(f"Median count: {median_val:.2f}           | {diag["Median"]}")
    print(f"Gini coefficient: {gini_val:.2f}       | {diag["Gini"]}")
    print(f"Kurtosis: {kurtosis_val:.2f}               | {diag["Kurtosis"]}")
    print(f"Entropy: {entropy_val:.2f}                | {diag["Entropy"]}")
    print(f"Type-Token Ratio (TTR): {ttr_val:.2f} | {diag["Mean"]}")
    print("----- Interprétation globale -----")
    print(interpretation)

def stats_tests_congress(df_congress):
    """
     Tests the following hypothesis: 
    - The Republican vocabulary is more concentrated, implying fewer bigrams, used more frequently and with more repetitions.
    - Tests the following hypothesis: The Democratic vocabulary is more diverse, implying more distinct bigrams, lower average frequence, and longer long tail.
    
    Inputs: 
    :param df_congress: Dataframe with columns "count_rep", "count_dem", "phrase" for each bigrams of the Congressional Records vocabulary.
    """

    for count, vocab in zip(["count_rep", "count_dem"], ["Republican vocabulary", "Democrat vocabulary"]):

        # Statistics: median, mean, kurtosis, gini
        mean_rep = df_congress[count].mean()
        median_rep = df_congress[count].median()

        kurt_rep = kurtosis(df_congress[count], fisher=False)

        gini_rep = gini_economic(df_congress[count])

        # Entropy
        pi_rep = df_congress[count] / sum(df_congress[count])
        
        entropy_rep = entropy(pi_rep)

        # Type-Token Ratio
        tokens_rep = df_congress[count].sum()
        types_rep = (df_congress[count] > 0).sum()

        ttr_rep = types_rep / tokens_rep

        # Distributions description
        df_congress[count].describe()

        # Conclusion
        plot_density_analysis(mean_rep, median_rep, gini_rep, kurt_rep, entropy_rep, ttr_rep, len(df_congress["phrase"]), len(df_congress[count]), vocab)



def main():
    # Import Congressional Records
    df_congress = import_Congress_Record_vocabulary()
    stats_tests_congress(df_congress)

if __name__ == "__main__":
    main()