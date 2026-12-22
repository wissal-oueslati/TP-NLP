"""Mini-fonctions utilitaires pour le TP d'apprentissage supervisé sur données textuelles."""

import json
import os
import re
import time

import joblib
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import SelectKBest, f_regression, r_regression
from sklearn.metrics import classification_report, f1_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

# gensim et keras/tensorflow (longs à charger) sont importés dans les fonctions qui les utilisent.


# ---------------------------------------------------------------------------
# Chargement des données
# ---------------------------------------------------------------------------

# load_csv : lit le fichier CSV (séparateur ";", encodage latin-1) dans un DataFrame.
def load_csv(path, sep=";", encoding="latin-1"):
    """Charge un fichier CSV avec pandas (le fichier Yelp n'est pas en UTF-8)."""
    return pd.read_csv(path, sep=sep, encoding=encoding)


# ---------------------------------------------------------------------------
# Analyse générale du jeu de données
# ---------------------------------------------------------------------------

# dataset_overview : résume le jeu de données (taille, types, valeurs manquantes, doublons).
def dataset_overview(df):
    """Résumé du jeu de données : dimensions, types, valeurs manquantes, doublons."""
    return {
        "n_lignes": df.shape[0],
        "n_colonnes": df.shape[1],
        "types": df.dtypes.to_dict(),
        "valeurs_manquantes": df.isna().sum().to_dict(),
        "doublons": int(df.duplicated().sum()),
    }


# remove_duplicates_and_na : supprime les lignes en double et celles avec des valeurs manquantes.
def remove_duplicates_and_na(df):
    """Supprime les lignes dupliquées et les lignes incomplètes."""
    return df.drop_duplicates().dropna().reset_index(drop=True)


# ---------------------------------------------------------------------------
# Analyse de la target
# ---------------------------------------------------------------------------

# target_distribution : nombre et pourcentage d'avis pour chaque note.
def target_distribution(df, target):
    """Effectifs et proportions (%) de chaque valeur de la target."""
    counts = df[target].value_counts().sort_index()
    return pd.DataFrame({
        "effectif": counts,
        "proportion_%": (100 * counts / counts.sum()).round(2),
    })


# imbalance_ratio : classe la plus fréquente / classe la plus rare (1 = équilibré).
def imbalance_ratio(df, target):
    """Rapport entre la classe majoritaire et la classe minoritaire."""
    counts = df[target].value_counts()
    return counts.max() / counts.min()


# plot_target_distribution : diagramme en barres du nombre d'avis par note.
def plot_target_distribution(df, target, ax=None):
    """Diagramme en barres de la distribution de la target."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    counts = df[target].value_counts().sort_index()
    bars = ax.bar(counts.index.astype(str), counts.values, color="steelblue")
    ax.bar_label(bars, labels=[f"{100 * v / counts.sum():.1f}%" for v in counts.values])
    ax.set_xlabel(target)
    ax.set_ylabel("Nombre de commentaires")
    ax.set_title(f"Distribution de la target « {target} »")
    return ax


# ---------------------------------------------------------------------------
# Analyse du texte
# ---------------------------------------------------------------------------

# add_text_length : ajoute une colonne avec le nombre de mots de chaque avis.
def add_text_length(df, text_col, new_col="n_mots"):
    """Ajoute une colonne contenant le nombre de mots de chaque texte."""
    df = df.copy()
    df[new_col] = df[text_col].str.split().str.len()
    return df


# length_stats_by_target : statistiques de longueur des avis pour chaque note.
def length_stats_by_target(df, target, length_col="n_mots"):
    """Statistiques descriptives de la longueur des textes par valeur de la target."""
    return df.groupby(target)[length_col].describe().round(1)


# plot_length_by_target : boxplot de la longueur des avis selon la note.
def plot_length_by_target(df, target, length_col="n_mots", ax=None):
    """Boxplot de la longueur des textes selon la target (sans valeurs extrêmes)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    classes = sorted(df[target].unique())
    data = [df.loc[df[target] == c, length_col] for c in classes]
    ax.boxplot(data, showfliers=False)
    ax.set_xticks(range(1, len(classes) + 1), [str(c) for c in classes])
    ax.set_xlabel(target)
    ax.set_ylabel("Nombre de mots")
    ax.set_title("Longueur des commentaires selon la note")
    return ax


# show_examples : affiche quelques avis au hasard pour chaque note.
def show_examples(df, target, text_col, n=1, max_chars=300, random_state=0):
    """Affiche n exemples de texte (tronqués) pour chaque valeur de la target."""
    for value, group in df.groupby(target):
        for text in group[text_col].sample(n, random_state=random_state):
            print(f"[{target}={value}] {text[:max_chars]}...\n")


# ---------------------------------------------------------------------------
# Modélisation du problème
# ---------------------------------------------------------------------------

# get_X_y : sépare les textes (X, entrée) et les notes (y, à prédire).
def get_X_y(df, text_col, target):
    """Sépare les variables explicatives (texte) et la target."""
    return df[text_col].values, df[target].values


# target_summary : statistiques de la target vue comme une variable numérique (moyenne, médiane, écart-type...).
def target_summary(y):
    """Statistiques descriptives de la target numérique."""
    return pd.Series(y).describe().round(3)


# round_stars : transforme une prédiction réelle en note entière entre 1 et 5 (ex. 3.7 -> 4).
def round_stars(y_pred, low=1, high=5):
    """Arrondi des prédictions à la note entière la plus proche, bornée entre low et high."""
    return np.clip(np.rint(y_pred), low, high).astype(int)


# ---------------------------------------------------------------------------
# Prétraitement du texte
# ---------------------------------------------------------------------------

# Mots de négation à garder : "not good" et "good" n'ont pas le même sens.
NEGATIONS = {"no", "not", "nor", "never"}

# Ressources NLTK utilisées par le prétraitement : {nom du paquet: chemin dans nltk_data}.
NLTK_RESOURCES = {
    "stopwords": "corpora/stopwords",
    "wordnet": "corpora/wordnet.zip",
    "punkt_tab": "tokenizers/punkt_tab",
    "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng",
}

# ensure_nltk_resources : télécharge les ressources NLTK absentes de la machine (une seule fois).
def ensure_nltk_resources(resources=NLTK_RESOURCES):
    """Télécharge les ressources NLTK manquantes."""
    for package, path in resources.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)


# get_stop_words : liste des stop words anglais de NLTK, sans les négations.
def get_stop_words(keep=NEGATIONS):
    """Stop words anglais NLTK privés des mots de négation."""
    ensure_nltk_resources()
    return set(stopwords.words("english")) - set(keep)


# to_lowercase : met tout le texte en minuscules.
def to_lowercase(text):
    """Transforme le texte en minuscules."""
    return text.lower()


# expand_negations : remplace "n't" par " not" (ex. "didn't" -> "did not") avant de retirer la ponctuation.
def expand_negations(text):
    """Remplace la contraction n't par ' not'."""
    return re.sub(r"n['’]t\b", " not", text)


# remove_punctuation : remplace tout ce qui n'est pas une lettre (ponctuation, chiffres, symboles) par un espace.
def remove_punctuation(text):
    """Ne garde que les lettres a-z et les espaces."""
    return re.sub(r"[^a-z\s]", " ", text)


# tokenize : découpe le texte en liste de mots.
def tokenize(text):
    """Découpe le texte en tokens avec NLTK."""
    return nltk.word_tokenize(text)


# remove_stop_words : retire les stop words et les mots d'une seule lettre.
def remove_stop_words(tokens, stop_words):
    """Supprime les stop words et les tokens trop courts."""
    return [t for t in tokens if t not in stop_words and len(t) > 1]


# to_wordnet_pos : convertit l'étiquette grammaticale NLTK (NN, VB, JJ, RB...) au format attendu par le lemmatiseur.
def to_wordnet_pos(tag):
    """Étiquette NLTK -> catégorie WordNet (nom par défaut)."""
    mapping = {"J": wordnet.ADJ, "V": wordnet.VERB, "R": wordnet.ADV}
    return mapping.get(tag[0], wordnet.NOUN)


# lemmatize : ramène chaque mot à sa forme de base selon sa classe grammaticale (ex. "loved" -> "love", "pizzas" -> "pizza").
def lemmatize(tokens, lemmatizer=WordNetLemmatizer()):
    """Lemmatisation de chaque token en tenant compte de sa classe grammaticale."""
    return [lemmatizer.lemmatize(word, to_wordnet_pos(tag)) for word, tag in nltk.pos_tag(tokens)]


# preprocess_text : enchaîne toutes les étapes sur un texte et renvoie le texte nettoyé (mots séparés par des espaces).
def preprocess_text(text, stop_words):
    """Pipeline complet de prétraitement d'un texte."""
    text = remove_punctuation(expand_negations(to_lowercase(text)))
    tokens = remove_stop_words(tokenize(text), stop_words)
    return " ".join(lemmatize(tokens))


# show_preprocessing_steps : affiche le résultat de chaque étape sur un texte, pour comprendre l'effet de chacune.
def show_preprocessing_steps(text, stop_words):
    """Affiche le texte après chaque étape du prétraitement."""
    steps = {"original": text}
    steps["minuscules"] = to_lowercase(steps["original"])
    steps["négations"] = expand_negations(steps["minuscules"])
    steps["sans ponctuation"] = remove_punctuation(steps["négations"])
    steps["tokens"] = tokenize(steps["sans ponctuation"])
    steps["sans stop words"] = remove_stop_words(steps["tokens"], stop_words)
    steps["lemmatisé"] = lemmatize(steps["sans stop words"])
    for name, value in steps.items():
        print(f"{name:>17} : {value}")


# preprocess_corpus : applique preprocess_text à tous les textes d'une colonne.
def preprocess_corpus(texts, stop_words):
    """Prétraite une série de textes."""
    return texts.apply(lambda t: preprocess_text(t, stop_words))


# load_or_preprocess : prétraite le corpus une seule fois puis le sauvegarde en CSV (le calcul prend plusieurs minutes).
def load_or_preprocess(df, text_col, path, stop_words, new_col="clean_text"):
    """Charge le corpus prétraité depuis path s'il existe, sinon le calcule et le sauvegarde."""
    if os.path.exists(path):
        return pd.read_csv(path, keep_default_na=False)
    df = df.copy()
    df[new_col] = preprocess_corpus(df[text_col], stop_words)
    df.to_csv(path, index=False)
    return df


# ---------------------------------------------------------------------------
# Séparation apprentissage / test
# ---------------------------------------------------------------------------

# split_train_test : coupe le DataFrame en train (pour apprendre) et test (pour évaluer), en gardant les mêmes proportions de notes (stratify).
def split_train_test(df, target, test_size=0.2, random_state=42):
    """Séparation stratifiée du DataFrame en jeu d'apprentissage et jeu de test."""
    return train_test_split(df, test_size=test_size, stratify=df[target], random_state=random_state)


# compare_distributions : compare côte à côte les proportions (%) de chaque note dans le train et le test.
def compare_distributions(df_train, df_test, target):
    """Proportions de la target dans le train et le test."""
    return pd.DataFrame({
        "train_%": (100 * df_train[target].value_counts(normalize=True)).round(2),
        "test_%": (100 * df_test[target].value_counts(normalize=True)).round(2),
    }).sort_index()


# ---------------------------------------------------------------------------
# Comparaison de modèles
# ---------------------------------------------------------------------------

# get_models : crée les 3 modèles de régression à comparer (forêt aléatoire, réseau de neurones à 2 couches cachées, KNN avec distance cosinus).
def get_models(random_state=42):
    """Dictionnaire {nom: modèle} des modèles de régression à comparer."""
    return {
        "Forêt aléatoire": RandomForestRegressor(n_estimators=100, max_features="sqrt",
                                                 n_jobs=-1, random_state=random_state),
        "Réseau de neurones": MLPRegressor(hidden_layer_sizes=(64, 32), early_stopping=True,
                                           max_iter=50, random_state=random_state),
        "KNN": KNeighborsRegressor(n_neighbors=15, metric="cosine", algorithm="brute", n_jobs=-1),
    }


# baseline_mae : MAE d'un modèle "naïf" qui prédit toujours la médiane du train (le score à battre).
def baseline_mae(y_train, y_test):
    """MAE obtenue en prédisant toujours la médiane du train."""
    return mean_absolute_error(y_test, np.full(len(y_test), np.median(y_train)))


# evaluate_model : entraîne un modèle sur le train, prédit le test (prédictions bornées entre 1 et 5), et renvoie la MAE et le temps de calcul.
def evaluate_model(model, X_train, y_train, X_test, y_test):
    """Entraînement + MAE sur le test."""
    start = time.time()
    model.fit(X_train, y_train)
    y_pred = np.clip(model.predict(X_test), 1, 5)
    return mean_absolute_error(y_test, y_pred), time.time() - start


# run_models : évalue chaque modèle et renvoie un tableau comparatif (MAE, temps), trié du meilleur (MAE la plus faible) au moins bon.
def run_models(models, X_train, y_train, X_test, y_test):
    """Compare plusieurs modèles de régression sur les mêmes données avec la MAE."""
    results = []
    for name, model in models.items():
        score, duration = evaluate_model(model, X_train, y_train, X_test, y_test)
        print(f"{name:<20} MAE = {score:.4f}  ({duration:.0f} s)")
        results.append({"modèle": name, "mae": round(score, 4), "temps_s": round(duration, 1)})
    return pd.DataFrame(results).set_index("modèle").sort_values("mae")


# ---------------------------------------------------------------------------
# Vectorisation : bag-of-words
# ---------------------------------------------------------------------------

# get_bow_vectorizer : crée un bag-of-words qui compte les mots de chaque texte (on garde les max_features mots les plus fréquents, présents dans au moins min_df textes).
def get_bow_vectorizer(max_features=5000, min_df=5, ngram_range=(1, 1)):
    """Vectoriseur bag-of-words (comptage des mots)."""
    return CountVectorizer(max_features=max_features, min_df=min_df, ngram_range=ngram_range)


# vectorize : apprend le vocabulaire sur le train uniquement (fit_transform), puis transforme le test avec ce même vocabulaire (transform).
def vectorize(vectorizer, train_texts, test_texts):
    """Vectorise le train et le test (vocabulaire appris sur le train)."""
    return vectorizer.fit_transform(train_texts), vectorizer.transform(test_texts)


# show_bow_example : affiche les mots comptés (et leur nombre) pour un texte, pour comprendre ce que voit le modèle.
def show_bow_example(vectorizer, text):
    """Affiche le vecteur bag-of-words d'un texte sous forme {mot: compte}."""
    vector = vectorizer.transform([text])
    words = vectorizer.get_feature_names_out()
    return {words[i]: round(float(c), 3) for i, c in zip(vector.indices, vector.data)}


# ---------------------------------------------------------------------------
# Vectorisation : TF-IDF
# ---------------------------------------------------------------------------

# get_tfidf_vectorizer : comme le bag-of-words, mais chaque mot est pondéré : fréquent dans l'avis (TF) et rare dans le corpus (IDF) = poids fort.
def get_tfidf_vectorizer(max_features=5000, min_df=5, ngram_range=(1, 1)):
    """Vectoriseur TF-IDF."""
    return TfidfVectorizer(max_features=max_features, min_df=min_df, ngram_range=ngram_range)


# show_idf : affiche les n mots avec le plus petit IDF (présents partout) et les n avec le plus grand IDF (rares).
def show_idf(vectorizer, n=10):
    """Mots les plus communs et les plus rares selon l'IDF."""
    idf = pd.Series(vectorizer.idf_, index=vectorizer.get_feature_names_out()).sort_values()
    return pd.DataFrame({"mots communs (IDF faible)": idf.index[:n], "IDF faible": idf.values[:n].round(2),
                         "mots rares (IDF fort)": idf.index[-n:], "IDF fort": idf.values[-n:].round(2)})


# compare_results : met côte à côte les MAE de plusieurs vectorisations (un tableau de run_models par vectorisation).
def compare_results(results_dict):
    """Tableau des MAE : une colonne par vectorisation, une ligne par modèle."""
    return pd.DataFrame({name: res["mae"] for name, res in results_dict.items()})


# save_results / load_results : enregistre et relit un tableau de MAE, pour comparer les résultats d'un notebook à l'autre.
def save_results(table, path):
    """Sauvegarde un tableau de résultats (CSV)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    table.round(4).to_csv(path)


def load_results(path):
    """Relit un tableau de résultats sauvegardé par save_results."""
    return pd.read_csv(path, index_col=0)


# ---------------------------------------------------------------------------
# Sélection de mots-clés (sélection de variables)
# ---------------------------------------------------------------------------

# select_keywords : garde les k mots les plus corrélés à la note (test F de régression, appris sur le train, appliqué au test).
def select_keywords(X_train, y_train, X_test, k):
    """Sélection des k meilleures variables par le test F de régression."""
    selector = SelectKBest(f_regression, k=k)
    return selector, selector.fit_transform(X_train, y_train), selector.transform(X_test)


# top_keywords : renvoie les n mots au score F le plus élevé, avec leur corrélation à la note (> 0 : bonne note, < 0 : mauvaise note).
def top_keywords(selector, vectorizer, X, y, n=30):
    """Les n mots-clés les plus liés à la note, avec le signe de leur corrélation."""
    names = vectorizer.get_feature_names_out()
    table = pd.DataFrame({"score F": selector.scores_, "corrélation": r_regression(X, y)}, index=names)
    return table.sort_values("score F", ascending=False).head(n).round(3)


# keyword_class_profile : pour chaque mot-clé, poids TF-IDF moyen dans chaque note (montre vers quelle note pointe le mot).
def keyword_class_profile(X, y, vectorizer, words):
    """Poids moyen de chaque mot (lignes) pour chaque note (colonnes)."""
    names = list(vectorizer.get_feature_names_out())
    idx = [names.index(w) for w in words]
    y = np.asarray(y)
    return pd.DataFrame({c: np.asarray(X[y == c][:, idx].mean(axis=0)).ravel() for c in np.unique(y)},
                        index=words).round(3)


# run_models_for_k : lance run_models pour plusieurs nombres de mots-clés k et renvoie un tableau des MAE (une colonne par k).
def run_models_for_k(X_train, y_train, X_test, y_test, ks):
    """Compare les modèles pour différents nombres de mots-clés sélectionnés."""
    results = {}
    for k in ks:
        print(f"--- k = {k} mots-clés ---")
        _, X_tr, X_te = select_keywords(X_train, y_train, X_test, k)
        results[f"k={k}"] = run_models(get_models(), X_tr, y_train, X_te, y_test)
    return compare_results(results)


# ---------------------------------------------------------------------------
# Réduction de dimension : SVD (LSA)
# ---------------------------------------------------------------------------

# reduce_with_svd : résume les milliers de colonnes (mots) en n_components "concepts" (appris sur le train, appliqué au test).
def reduce_with_svd(X_train, X_test, n_components=100, random_state=42):
    """TruncatedSVD : projection des documents dans l'espace des concepts."""
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    return svd, svd.fit_transform(X_train), svd.transform(X_test)


# print_top_words : affiche les n_top_words mots les plus importants de chaque concept (fonction fournie dans l'énoncé).
def print_top_words(model, feature_names, n_top_words, n_concepts=None):
    """Mots les plus pertinents de chaque concept."""
    for topic_idx, topic in enumerate(model.components_[:n_concepts]):
        message = "Concept #%d: " % topic_idx
        message += " ".join([feature_names[i] for i in topic.argsort()[:-n_top_words - 1:-1]])
        print(message)
    print()


# ---------------------------------------------------------------------------
# Word2Vec : apprentissage et évaluation du plongement lexical
# ---------------------------------------------------------------------------

# to_token_lists : transforme chaque texte nettoyé en liste de mots (format attendu par Word2Vec).
def to_token_lists(texts):
    """Liste de listes de mots à partir de textes déjà prétraités."""
    return [t.split() for t in texts]


# train_word2vec : apprend un Word2Vec (chaque mot -> vecteur de vector_size nombres) à partir des mots voisins dans une fenêtre de window mots.
def train_word2vec(sentences, vector_size=100, window=5, min_count=5, sg=1, epochs=10, seed=42):
    """Entraîne un modèle Word2Vec (sg=1 : skip-gram, sg=0 : CBOW)."""
    from gensim.models import Word2Vec
    return Word2Vec(sentences, vector_size=vector_size, window=window, min_count=min_count,
                    sg=sg, epochs=epochs, seed=seed, workers=4)


# load_or_train_word2vec : entraîne le Word2Vec une seule fois puis le sauvegarde (rechargé directement les fois suivantes).
def load_or_train_word2vec(sentences, path, **params):
    """Charge le modèle Word2Vec depuis path s'il existe, sinon l'entraîne et le sauvegarde."""
    from gensim.models import Word2Vec
    if os.path.exists(path):
        return Word2Vec.load(path)
    model = train_word2vec(sentences, **params)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    model.save(path)
    return model


# similar_words_table : pour chaque mot, ses topn voisins les plus proches dans l'espace Word2Vec (une colonne par mot).
def similar_words_table(wv, words, topn=8):
    """Tableau des mots les plus similaires (similarité cosinus) pour chaque mot."""
    return pd.DataFrame({w: [f"{m} ({s:.2f})" for m, s in wv.most_similar(w, topn=topn)] for w in words})


# similarity_pairs : similarité cosinus entre des paires de mots (1 = même sens/contexte, 0 = aucun lien).
def similarity_pairs(wv, pairs):
    """Similarité cosinus pour une liste de paires de mots."""
    return pd.DataFrame([(a, b, round(float(wv.similarity(a, b)), 3)) for a, b in pairs],
                        columns=["mot 1", "mot 2", "similarité"])


# analogy : résout "a est à b ce que c est à ?" avec le calcul vectoriel b - a + c.
def analogy(wv, a, b, c, topn=3):
    """Analogie a:b :: c:? par arithmétique de vecteurs."""
    return [(m, round(s, 2)) for m, s in wv.most_similar(positive=[b, c], negative=[a], topn=topn)]


# plot_words_2d : projette les vecteurs de groupes de mots en 2D (ACP) et les affiche, une couleur par groupe.
def plot_words_2d(wv, groups, ax=None):
    """Nuage de points 2D des mots (dictionnaire {nom du groupe: liste de mots})."""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 7))
    words = [w for ws in groups.values() for w in ws]
    coords = PCA(n_components=2).fit_transform(wv[words])
    i = 0
    for name, ws in groups.items():
        pts = coords[i:i + len(ws)]
        ax.scatter(pts[:, 0], pts[:, 1], label=name, s=40)
        for (x, y), w in zip(pts, ws):
            ax.annotate(w, (x, y), xytext=(4, 3), textcoords="offset points", fontsize=9)
        i += len(ws)
    ax.legend()
    ax.set_title("Projection ACP des vecteurs Word2Vec")
    return ax


# ---------------------------------------------------------------------------
# Vectorisation des avis avec Word2Vec
# ---------------------------------------------------------------------------

# word2vec_mean : vecteur d'un avis = moyenne des vecteurs de ses mots (mots inconnus ignorés, vecteur nul si aucun mot connu). Inspirée de word2vec_generator de l'énoncé.
def word2vec_mean(token_lists, wv):
    """Moyenne des vecteurs Word2Vec des mots de chaque texte."""
    X = np.zeros((len(token_lists), wv.vector_size))
    for i, tokens in enumerate(token_lists):
        known = [w for w in tokens if w in wv.key_to_index]
        if known:
            X[i] = wv[known].mean(axis=0)
    return X


# word2vec_tfidf : vecteur d'un avis = moyenne des vecteurs de ses mots pondérée par leur poids TF-IDF dans l'avis (TF-IDF appris sur le train).
def word2vec_tfidf(train_texts, test_texts, wv):
    """Moyenne pondérée TF-IDF des vecteurs Word2Vec (train et test)."""
    train_words = {w for t in train_texts for w in t.split()}
    vocab = [w for w in wv.index_to_key if w in train_words]  # mots du train connus du Word2Vec
    tfidf = TfidfVectorizer(vocabulary=vocab, token_pattern=r"\S+")
    T_train, T_test = tfidf.fit_transform(train_texts), tfidf.transform(test_texts)
    E = wv[vocab]  # une ligne par mot du vocabulaire

    def weighted_mean(T):
        sums = np.asarray(T.sum(axis=1)).ravel()
        sums[sums == 0] = 1
        return (T @ E) / sums[:, None]

    return weighted_mean(T_train), weighted_mean(T_test)


# ---------------------------------------------------------------------------
# Word2Vec pré-entraîné (Google News)
# ---------------------------------------------------------------------------

# load_pretrained_word2vec : charge un Word2Vec pré-entraîné au format binaire, limité aux `limit` mots les plus fréquents (pour économiser la mémoire).
def load_pretrained_word2vec(path, limit=300000):
    """Charge les vecteurs pré-entraînés (KeyedVectors) des `limit` mots les plus fréquents."""
    from gensim.models import KeyedVectors
    return KeyedVectors.load_word2vec_format(path, binary=True, limit=limit)


# load_full_pretrained_word2vec : charge les 3 millions de mots du modèle Google sans mettre ses 3,6 Go en RAM.
# 1re fois : conversion du .gz en format gensim (vecteurs écrits sur le disque au fur et à mesure, quelques minutes).
# Fois suivantes : ouverture en memory-mapping (mmap='r') : les vecteurs restent sur le disque et ne sont lus qu'à la demande.
def load_full_pretrained_word2vec(gz_path, kv_path):
    """Modèle Word2Vec binaire complet, converti une fois en `kv_path` puis ouvert en mmap."""
    from gensim.models import KeyedVectors
    if not os.path.exists(kv_path):
        _convert_word2vec_bin(gz_path, kv_path)
    return KeyedVectors.load(kv_path, mmap="r")


def _convert_word2vec_bin(gz_path, kv_path):
    """Lit un Word2Vec au format binaire (.gz) mot par mot et l'enregistre au format gensim."""
    import gzip
    from gensim.models import KeyedVectors
    tmp_path = kv_path + ".tmp.npy"
    with gzip.open(gz_path, "rb") as f:
        n_words, dim = map(int, f.readline().split())
        vectors = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.float32, shape=(n_words, dim))
        words, row_bytes = [], 4 * dim
        for i in range(n_words):
            word = bytearray()
            while (ch := f.read(1)) != b" ":
                if ch != b"\n":
                    word += ch
            words.append(word.decode("utf-8", errors="replace"))
            vectors[i] = np.frombuffer(f.read(row_bytes), dtype=np.float32)
    kv = KeyedVectors(dim, count=0)
    kv.index_to_key = words
    kv.key_to_index = {w: i for i, w in enumerate(words)}
    kv.vectors = vectors
    kv.save(kv_path)  # écrit kv_path et kv_path + '.vectors.npy'
    del kv, vectors
    os.remove(tmp_path)


# load_or_build_corpus_word2vec : garde du modèle complet de Google (3 M de mots) uniquement les mots de notre corpus.
# Le modèle complet ne tient pas en RAM ; or seuls les mots de nos avis servent à la vectorisation.
# Google distingue les majuscules : si « toronto » est absent, on prend le vecteur de « Toronto » (ou « TORONTO »).
# Construit une seule fois (process léger : lecture en mmap des seules lignes utiles), puis rechargé directement (quelques Mo).
def load_or_build_corpus_word2vec(path, words, full_kv_path, gz_path):
    """Vecteurs Google des seuls mots `words`, avec repli sur la forme en majuscule."""
    from gensim.models import KeyedVectors
    if os.path.exists(path):
        return KeyedVectors.load(path)
    full = load_full_pretrained_word2vec(gz_path, full_kv_path)
    found = {}
    for w in set(words):
        for candidate in (w, w.capitalize(), w.upper()):
            i = full.key_to_index.get(candidate)
            if i is not None:
                found[w] = i
                break
    keys = sorted(found, key=found.get)  # même ordre que le modèle de Google (mots fréquents d'abord)
    small = KeyedVectors(full.vector_size, count=0)
    small.add_vectors(keys, np.asarray(full.vectors[[found[w] for w in keys]]))
    del full
    small.save(path)
    return small


# vocabulary_coverage : part des mots du corpus (occurrences et mots distincts) qui ont un vecteur dans le modèle.
def vocabulary_coverage(token_lists, wv):
    """Couverture du vocabulaire du corpus par le modèle Word2Vec."""
    counts = pd.Series([w for tokens in token_lists for w in tokens]).value_counts()
    known = counts.index.isin(list(wv.key_to_index))
    return {"mots distincts couverts (%)": round(100 * known.mean(), 1),
            "occurrences couvertes (%)": round(100 * counts[known].sum() / counts.sum(), 1),
            "mots fréquents absents": list(counts[~known].index[:15])}


# odd_one_out : pour chaque liste de mots, trouve l'intrus (le mot le plus éloigné des autres), comme dans le notebook Word2Vec_creation.
def odd_one_out(wv, word_lists):
    """Intrus de chaque liste de mots selon le modèle."""
    return pd.DataFrame({"mots": [", ".join(ws) for ws in word_lists],
                         "intrus": [wv.doesnt_match(ws) for ws in word_lists]})


# ---------------------------------------------------------------------------
# Pipeline TF-IDF + mots-clés + réseau de neurones (meilleur traitement de la partie 1)
# ---------------------------------------------------------------------------

# clean_texts : prétraite une liste de textes bruts (utilisée comme première étape du pipeline).
def clean_texts(texts):
    """Prétraitement complet d'une liste de textes (stop words anglais sans les négations)."""
    stop_words = get_stop_words()
    return [preprocess_text(t, stop_words) for t in texts]


# build_tfidf_keywords_mlp_pipeline : enchaîne prétraitement -> TF-IDF + bigrammes -> sélection des k mots-clés -> réseau de neurones.
def build_tfidf_keywords_mlp_pipeline(k=2000, random_state=42):
    """Pipeline TF-IDF + mots-clés + réseau de neurones (entrée : texte brut, sortie : note réelle)."""
    return Pipeline([
        ("pretraitement", FunctionTransformer(clean_texts)),
        ("tfidf", get_tfidf_vectorizer(max_features=10000, ngram_range=(1, 2))),
        ("mots_cles", SelectKBest(f_regression, k=k)),
        ("modele", get_models(random_state)["Réseau de neurones"]),
    ])


# rounded_scores : évalue les notes arrondies (1 à 5) : % de notes exactes, % à une étoile près, MAE après arrondi.
def rounded_scores(y_true, y_pred):
    """Scores sur les prédictions arrondies en étoiles."""
    stars = round_stars(y_pred)
    gap = np.abs(np.asarray(y_true) - stars)
    return {"note exacte (%)": round(100 * (gap == 0).mean(), 1),
            "à 1 étoile près (%)": round(100 * (gap <= 1).mean(), 1),
            "MAE après arrondi": round(gap.mean(), 3)}


# predict_stars : prédit la note de nouveaux avis (valeur réelle + note arrondie en étoiles).
def predict_stars(pipeline, texts):
    """Tableau texte / prédiction / note en étoiles pour de nouveaux avis."""
    pred = pipeline.predict(texts)
    return pd.DataFrame({"avis": texts, "prédiction": pred.round(2), "étoiles": round_stars(pred)})


# save_pipeline / load_pipeline : sauvegarde et recharge un pipeline entraîné (fichier joblib).
def save_pipeline(pipeline, path):
    """Sauvegarde le pipeline entraîné."""
    joblib.dump(pipeline, path)


def load_pipeline(path):
    """Recharge un pipeline sauvegardé."""
    return joblib.load(path)


# ---------------------------------------------------------------------------
# LSTM sur les vecteurs Word2Vec (notebook LSTM_w2v_Entraine)
# ---------------------------------------------------------------------------

# texts_to_padded_sequences : chaque avis (liste de mots) devient une suite d'indices Word2Vec de longueur fixe maxlen.
# Mots hors vocabulaire ignorés ; padding (et troncature) au début avec l'indice len(vocabulaire), dont le vecteur est nul.
def texts_to_padded_sequences(token_lists, wv, maxlen):
    """Séquences d'indices Word2Vec, ramenées à maxlen tokens (on garde les derniers)."""
    from keras.utils import pad_sequences
    sequences = [[wv.key_to_index[w] for w in tokens if w in wv.key_to_index] for tokens in token_lists]
    return pad_sequences(sequences, maxlen=maxlen, value=len(wv))


# embedding_matrix : matrice (vocabulaire + 1, dimension) des vecteurs Word2Vec ; la dernière ligne (padding) reste à zéro.
def embedding_matrix(wv):
    """Vecteurs Word2Vec + une ligne de zéros pour le padding."""
    matrix = np.zeros((len(wv) + 1, wv.vector_size))
    matrix[:-1] = wv.vectors
    return matrix


# build_lstm_regressor : réseau Embedding (Word2Vec gelé) -> couche(s) récurrente(s) -> Dense(1) qui prédit la note.
# architecture : 'lstm' (LSTM simple), 'bilstm' (LSTM bidirectionnel), 'stacked' (2 BiLSTM empilés).
def build_lstm_regressor(embeddings, maxlen, architecture="lstm", units=100):
    """Modèle Keras de régression de la note à partir des séquences de mots."""
    from keras.models import Sequential
    from keras.layers import Input, Embedding, LSTM, Bidirectional, Dense
    model = Sequential()
    model.add(Input(shape=(maxlen,)))
    model.add(Embedding(embeddings.shape[0], embeddings.shape[1], weights=[embeddings], trainable=False))
    if architecture == "lstm":
        model.add(LSTM(units, dropout=0.2))
    elif architecture == "bilstm":
        model.add(Bidirectional(LSTM(units, recurrent_dropout=0.2), merge_mode="concat"))
    elif architecture == "stacked":
        model.add(Bidirectional(LSTM(units, recurrent_dropout=0.2, return_sequences=True), merge_mode="concat"))
        model.add(Bidirectional(LSTM(units, recurrent_dropout=0.2), merge_mode="concat"))
    else:
        raise ValueError(architecture)
    model.add(Dense(1))
    model.compile(loss="mean_absolute_error", optimizer="adam", metrics=["mean_absolute_error"])
    return model


# load_or_train_keras : entraîne le réseau (arrêt anticipé sur la validation) puis le sauvegarde avec son historique.
# Validation : validation_data si elle est fournie, sinon 10 % du train.
# S'il a déjà été entraîné, il est rechargé directement (l'entraînement prend plusieurs minutes) ; historique None s'il n'a pas été sauvegardé.
def load_or_train_keras(model, X_train, y_train, path, epochs=10, batch_size=128, validation_data=None):
    """Modèle entraîné et historique {métrique: valeurs par epoch}."""
    from keras.models import load_model
    from keras.callbacks import EarlyStopping
    history_path = path + ".history.json"
    if os.path.exists(path):
        if not os.path.exists(history_path):
            return load_model(path), None
        with open(history_path) as f:
            return load_model(path), json.load(f)
    early_stop = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    validation = {"validation_data": validation_data} if validation_data is not None else {"validation_split": 0.1}
    history = model.fit(X_train, np.asarray(y_train), epochs=epochs, batch_size=batch_size, verbose=2,
                        callbacks=[early_stop], **validation)
    history = {k: [float(v) for v in values] for k, values in history.history.items()}
    model.save(path)
    with open(history_path, "w") as f:
        json.dump(history, f)
    return model, history


# plot_history : courbes d'une métrique (par défaut la perte, ici la MAE) sur le train et la validation au fil des epochs.
def plot_history(history, title="", ax=None, metric="loss", ylabel="MAE"):
    """Évolution d'une métrique (train / validation)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    epochs = range(1, len(history[metric]) + 1)
    ax.plot(epochs, history[metric], "b-", label="Train")
    ax.plot(epochs, history["val_" + metric], "r--", label="Validation")
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.legend()
    return ax


# keras_mae : MAE sur le test, prédictions bornées entre 1 et 5 (comme evaluate_model, pour comparer avec la partie 1).
def keras_mae(model, X_test, y_test):
    """MAE du réseau sur le test."""
    return mean_absolute_error(y_test, predict_notes(model, X_test))


# predict_notes : notes prédites par le réseau (valeurs réelles bornées entre 1 et 5).
def predict_notes(model, X):
    """Prédictions du réseau de régression, bornées entre 1 et 5."""
    return np.clip(model.predict(X, verbose=0).ravel(), 1, 5)


# validation_mae : MAE sur les 10 % du train gardés par Keras pour la validation (validation_split prend les derniers exemples).
def validation_mae(model, X_train, y_train, validation_split=0.1):
    """MAE de validation d'un réseau, pour choisir entre plusieurs réseaux sans regarder le test."""
    start = int(len(X_train) * (1 - validation_split))
    return keras_mae(model, X_train[start:], y_train[start:])


# compare_predictions : tableau vraie note / note prédite / note arrondie / écart pour n avis tirés au hasard.
def compare_predictions(texts, y_true, y_pred, n=10, max_chars=90, random_state=0):
    """Compare quelques notes prédites aux notes réelles."""
    table = pd.DataFrame({"avis": [t[:max_chars] for t in texts], "vraie note": np.asarray(y_true),
                          "prédiction": np.round(y_pred, 2), "arrondi": round_stars(y_pred)})
    table["écart"] = (table["prédiction"] - table["vraie note"]).abs().round(2)
    return table.sample(n, random_state=random_state).sort_values("vraie note")


# mae_by_star : MAE et prédiction moyenne pour chaque vraie note (montre quelles notes sont les plus difficiles à prédire).
def mae_by_star(y_true, y_pred):
    """MAE du modèle pour chaque valeur réelle de la note."""
    table = pd.DataFrame({"note": np.asarray(y_true), "prédiction moyenne": y_pred})
    table["MAE"] = (table["note"] - y_pred).abs()
    return table.groupby("note").mean().round(3)


# trace_shapes : forme des données à la sortie de chaque couche pour quelques avis (pour suivre le trajet avis -> vecteurs -> note).
def trace_shapes(model, X):
    """Tableau couche / forme de la sortie, pour le lot de séquences X."""
    from keras.models import Model
    rows = [("séquences d'indices (entrée)", X.shape)]
    for layer in model.layers:
        rows.append((layer.name, Model(model.inputs, layer.output).predict(X, verbose=0).shape))
    return pd.DataFrame(rows, columns=["couche", "forme de la sortie"])


# lstm_features : sortie de la dernière couche récurrente = un vecteur par avis, utilisable par d'autres modèles ML.
def lstm_features(model, X):
    """Représentation des textes apprise par le LSTM (avant la couche de sortie)."""
    from keras.models import Model
    extractor = Model(inputs=model.inputs, outputs=model.layers[-2].output)
    return extractor.predict(X, verbose=0)


# ---------------------------------------------------------------------------
# Partie 2 : prédiction multi-label sur les abstracts PubMed (LSTM)
# ---------------------------------------------------------------------------

# get_multilabel_X_y : texte (une colonne) et matrice binaire des labels (une colonne par label, 1 = label présent).
def get_multilabel_X_y(df, text_col, labels):
    """Textes et matrice Y (n_textes, n_labels)."""
    return df[text_col].fillna("").values, df[labels].values.astype("float32")


# plot_label_distribution : proportion de textes portant chaque label, et nombre de labels par texte.
def plot_label_distribution(Y, labels):
    """Deux graphiques : fréquence de chaque label, nombre de labels par texte."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    pd.Series(Y.mean(axis=0), index=labels).sort_values().plot.barh(ax=axes[0], color="steelblue")
    axes[0].set_title("Proportion de textes portant chaque label")
    axes[0].set_xlabel("Proportion")
    pd.Series(Y.sum(axis=1)).value_counts().sort_index().plot.bar(ax=axes[1], color="steelblue")
    axes[1].set_title("Nombre de labels par texte")
    axes[1].set_xlabel("Nombre de labels")
    plt.tight_layout()
    return fig


# split_train_val_test : découpage aléatoire en train / validation / test (stratify impossible avec plusieurs labels par texte).
def split_train_val_test(texts, Y, test_size=0.33, val_size=0.1, random_state=1):
    """Renvoie X_train, X_val, X_test, y_train, y_val, y_test ; la validation est prise dans le train."""
    X_train, X_test, y_train, y_test = train_test_split(texts, Y, test_size=test_size, shuffle=True, random_state=random_state)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=val_size, shuffle=True, random_state=random_state)
    return X_train, X_val, X_test, y_train, y_val, y_test


# label_proportions : proportion de chaque label dans chaque base, pour vérifier que le découpage les conserve.
def label_proportions(labels, **splits):
    """Tableau base x label des proportions (ex. label_proportions(LABELS, train=y_train, test=y_test))."""
    return pd.DataFrame({name: y.mean(axis=0) for name, y in splits.items()}, index=labels).round(3).T


# simple_tokenize : prétraitement minimal (minuscules, sans ponctuation ni chiffres) avec gensim.simple_preprocess.
def simple_tokenize(texts):
    """Liste de listes de mots."""
    from gensim.utils import simple_preprocess
    return [simple_preprocess(t) for t in texts]


# known_lengths : nombre de mots de chaque texte qui ont un vecteur Word2Vec (longueur réelle de la séquence).
def known_lengths(token_lists, wv):
    """Longueur de chaque texte en mots connus du Word2Vec."""
    return pd.Series([sum(w in wv.key_to_index for w in tokens) for tokens in token_lists])


# texts_to_masked_sequences : comme texts_to_padded_sequences, mais l'indice 0 est réservé au padding (mots décalés de +1).
# Padding à la fin et troncature à la fin (on garde le début du texte) ; utilisé avec mask_zero=True dans l'Embedding.
def texts_to_masked_sequences(token_lists, wv, maxlen):
    """Séquences d'indices (0 = padding) de longueur maxlen."""
    from keras.utils import pad_sequences
    sequences = [[wv.key_to_index[w] + 1 for w in tokens if w in wv.key_to_index] for tokens in token_lists]
    return pad_sequences(sequences, maxlen=maxlen, padding="post", truncating="post", value=0)


# masked_embedding_matrix : matrice des vecteurs Word2Vec avec une ligne de zéros en première position (indice 0 = padding).
def masked_embedding_matrix(wv):
    """Ligne 0 = padding, ligne i + 1 = vecteur du mot i."""
    matrix = np.zeros((len(wv) + 1, wv.vector_size))
    matrix[1:] = wv.vectors
    return matrix


# build_multilabel_lstm : Embedding Word2Vec gelé (padding ignoré) -> BiLSTM -> Dropout -> Dense(n_labels, sigmoïde).
# Une sigmoïde par label (probabilités indépendantes) et la binary cross-entropy : n_labels classifications binaires.
def build_multilabel_lstm(embeddings, maxlen, n_labels, units=64, dropout=0.3):
    """Modèle Keras multi-label compilé (perte binary cross-entropy, métrique AUC multi-label)."""
    import tensorflow as tf
    from keras.models import Sequential
    from keras.layers import Input, Embedding, LSTM, Bidirectional, Dense, Dropout
    model = Sequential()
    model.add(Input(shape=(maxlen,)))
    model.add(Embedding(embeddings.shape[0], embeddings.shape[1], weights=[embeddings],
                        trainable=False, mask_zero=True))
    model.add(Bidirectional(LSTM(units, dropout=0.2)))
    model.add(Dropout(dropout))
    model.add(Dense(n_labels, activation="sigmoid"))
    model.compile(loss="binary_crossentropy", optimizer="adam",
                  metrics=[tf.keras.metrics.AUC(multi_label=True, name="auc")])
    return model


# tune_thresholds : pour chaque label, le seuil de décision qui maximise son F1 sur la validation.
def tune_thresholds(y_val, proba_val, grid=np.arange(0.05, 0.95, 0.01)):
    """Un seuil par label (tableau de taille n_labels)."""
    return np.array([grid[np.argmax([f1_score(y_val[:, j], proba_val[:, j] >= t, zero_division=0) for t in grid])]
                     for j in range(y_val.shape[1])])


# multilabel_f1 : Macro F1 (moyenne des F1 des labels, chaque label pèse autant) et Micro F1 (toutes les décisions ensemble).
def multilabel_f1(y_true, y_pred):
    """Macro F1 et Micro F1."""
    return {"Macro F1": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
            "Micro F1": round(f1_score(y_true, y_pred, average="micro", zero_division=0), 4)}


# baseline_all_labels : modèle naïf qui attribue tous les labels à chaque texte (score à battre).
def baseline_all_labels(y_true):
    """Macro F1 et Micro F1 obtenus en prédisant toujours tous les labels."""
    return multilabel_f1(y_true, np.ones_like(y_true))


# show_multilabel_examples : labels réels et prédits pour les n premiers textes, avec les labels oubliés et ajoutés à tort.
def show_multilabel_examples(texts, y_true, y_pred, labels, n=5, max_chars=80):
    """Compare les ensembles de labels réels et prédits."""
    names = np.asarray(labels)
    decode = lambda row: " ".join(names[np.asarray(row, dtype=bool)])
    y_true, y_pred = np.asarray(y_true[:n], dtype=bool), np.asarray(y_pred[:n], dtype=bool)
    return pd.DataFrame({"abstract": [t[:max_chars] for t in texts[:n]],
                         "labels réels": [decode(r) for r in y_true],
                         "labels prédits": [decode(r) for r in y_pred],
                         "oubliés": [decode(r) for r in y_true & ~y_pred],
                         "en trop": [decode(r) for r in y_pred & ~y_true]})


# f1_per_label : tableau par label (fréquence, seuil, précision, rappel, F1 au seuil 0,5 et avec les seuils optimisés).
def f1_per_label(y_true, y_pred_05, y_pred, thresholds, labels, label_names):
    """Détail des scores par label, trié du F1 le plus faible au plus élevé."""
    report = classification_report(y_true, y_pred, target_names=labels, zero_division=0, output_dict=True)
    return pd.DataFrame({
        "catégorie": [label_names[l] for l in labels],
        "fréquence test": y_true.mean(axis=0),
        "seuil": thresholds,
        "précision": [report[l]["precision"] for l in labels],
        "rappel": [report[l]["recall"] for l in labels],
        "F1 (seuil 0.5)": f1_score(y_true, y_pred_05, average=None, zero_division=0),
        "F1 (seuil optimisé)": [report[l]["f1-score"] for l in labels]}, index=labels).round(3).sort_values("F1 (seuil optimisé)")


# plot_f1_per_label : F1 de chaque label sur le test, avec le seuil 0,5 et avec les seuils optimisés.
def plot_f1_per_label(per_label):
    """Barres horizontales des F1 par label."""
    ax = per_label[["F1 (seuil 0.5)", "F1 (seuil optimisé)"]].plot.barh(figsize=(7, 5))
    ax.set_title("F1 par label sur le test")
    ax.set_xlabel("F1")
    plt.tight_layout()
    return ax
