# Atelier 1 : Traitement de données textuelles

M2 Data Science, Machine Learning 2 (Université Claude Bernard Lyon 1). Sujet : [docs/sujet_atelier.pdf](docs/sujet_atelier.pdf).

- **Partie 1** : prédire la note (1 à 5 étoiles) d'un avis Yelp à partir de son texte. Modélisation : **régression**, score : **MAE** (en étoiles, plus petit = meilleur).
- **Partie 2** : prédire les catégories MeSH (14 labels, plusieurs par texte) d'un résumé PubMed avec un LSTM. Score : **F1 macro**.

## Résultats

**Yelp** (même jeu de test de 9 474 avis pour tous les modèles)

| Approche | MAE (étoiles) |
|---|---|
| Modèle naïf (prédit toujours 4) | 1,115 |
| Bag-of-words + réseau de neurones | 0,635 |
| TF-IDF + bigrammes + réseau de neurones | 0,576 |
| Moyenne de notre Word2Vec + réseau de neurones | 0,570 |
| TF-IDF + bigrammes + 2 000 mots-clés + réseau de neurones (pipeline) | 0,542 |
| LSTM + Word2Vec de Google | 0,483 |
| **LSTM + notre Word2Vec** | **0,474** |

**PubMed** (16 500 résumés de test)

| Approche | F1 macro |
|---|---|
| Modèle naïf (prédit tous les labels) | 0,529 |
| BiLSTM, seuil de 0,5 | 0,726 |
| **BiLSTM, un seuil par label choisi sur la validation** | **0,755** |

## Organisation

```
TP-NLP/
├── notebooks/                            à exécuter dans cet ordre
│   ├── TP_partie1.ipynb                  1. analyse, prétraitement, BoW, TF-IDF, mots-clés, SVD, pipeline
│   ├── TP_word2vec.ipynb                 2. Word2Vec appris sur Yelp, puis Word2Vec de Google
│   ├── LSTM_w2v_Entraine.ipynb           3. LSTM sur Yelp avec notre Word2Vec
│   ├── LSTM_w2v_Google.ipynb             4. LSTM sur Yelp avec les vecteurs de Google
│   └── LSTM_w2v_PubMed_multilabel.ipynb  5. LSTM multi-label sur PubMed (indépendant des autres)
├── reports/                              les notebooks en rapports HTML avec sommaire (ouvrir index.html)
├── src/
│   ├── utils.py                          toutes les mini-fonctions, importées par les notebooks
│   └── export_html.py                    génère reports/ à partir des notebooks
├── data/                                 jeux de données et avis prétraités (yelp_clean.csv)
├── models/                               modèles entraînés et historiques d'entraînement
├── results/                              tableaux de scores, partagés entre les notebooks
├── docs/                                 sujet du TP
└── archive/                              non rendu : 1re version en classification, notebook Moodle d'origine
```

## Installation

Python **3.11** est nécessaire. Les versions sont figées dans `requirements.txt` : les modèles `.keras` sauvegardés ne se rechargent pas avec TensorFlow 2.15 ou plus.

```bash
python3.11 -m venv .venv            # Windows : py -3.11 -m venv .venv
source .venv/bin/activate           # Windows : .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Les ressources NLTK manquantes sont téléchargées automatiquement au premier lancement.

## Données

| Fichier | Dans le dépôt | Utilité |
|---|---|---|
| `data/yelp-text-by-stars.csv` | oui | partie 1 |
| `data/yelp_clean.csv` | oui | avis prétraités ; recalculé s'il est absent |
| `data/PubMed-multi-label-dataset.csv` | **non** (120 Mo, limite GitHub : 100 Mo) | partie 2, à copier depuis Moodle |
| `models/word2vec-google-news-300-yelp.kv` | oui | vecteurs de Google des mots de notre corpus |
| `models/word2vec-google-news-300.gz` | **non** (1,7 Go) | seulement pour reconstruire le fichier précédent ([téléchargement](https://github.com/piskvorky/gensim-data/releases/tag/word2vec-google-news-300)) |

## Rapports HTML

Ouvrir `reports/index.html` dans un navigateur (aucune installation nécessaire). Après une modification des notebooks, les régénérer avec :

```bash
python src/export_html.py
```

## Réentraîner un modèle

Les modèles longs à entraîner sont rechargés depuis `models/` s'ils existent. Pour réentraîner un réseau, supprimer son fichier `.keras` et relancer le notebook ; pour un Word2Vec, supprimer son fichier `.model`.
