# 🎬 Movie Recommendation System

A complete movie recommendation system built with Python, featuring two recommendation algorithms, an interactive web UI, and a full Jupyter notebook walkthrough.

![Movie Recommender Screenshot](https://via.placeholder.com/800x400?text=Movie+Recommender+Screenshot)

---

## 🚀 Quick Start

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd movie-recommender

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the models (downloads dataset automatically)
python train.py

# 4. Launch the web UI
streamlit run app.py

# 5. (Optional) Open the Jupyter notebook
jupyter notebook notebook.ipynb
```

---

## 🧠 How It Works

### Item-Based Collaborative Filtering
This algorithm finds movies that are similar to movies you've already enjoyed. It builds a matrix of every movie vs. every other movie using cosine similarity — movies that tend to receive similar ratings from the same users are considered "similar." When recommending for you, it looks at what you've rated highly and finds unrated movies that are most similar to your favourites.

### SVD (Singular Value Decomposition)
SVD is a matrix factorisation technique that decomposes the giant user-movie ratings matrix into smaller latent factor matrices. Each user and each movie gets a compact vector of hidden features (e.g., "how action-oriented is this movie?"). To predict a rating, the model simply takes the dot product of the user's and movie's latent vectors. This captures complex patterns that simple similarity measures can miss.

---

## 📁 Project Structure

```
movie-recommender/
├── data/                        # Raw dataset (auto-downloaded, git-ignored)
│   └── ml-100k/                 # MovieLens 100K files
├── models/                      # Saved trained model artifacts
│   ├── item_cf.pkl              # Item-Based CF similarity matrix
│   └── svd_model.pkl            # Trained SVD model
├── recommender/                 # Core recommendation engine
│   ├── __init__.py              # Package exports
│   ├── data_loader.py           # Download + parse MovieLens 100K
│   ├── item_cf.py               # Item-Based Collaborative Filtering
│   ├── svd_model.py             # SVD model (scikit-surprise)
│   └── utils.py                 # Shared helpers (Bayesian avg, genre parser)
├── app.py                       # Streamlit web UI (4 tabs)
├── train.py                     # One-shot training script
├── notebook.ipynb               # End-to-end Jupyter walkthrough
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

---

## 🎯 Features

| Feature | Description |
|---|---|
| 🏆 **Top Movies** | Bayesian-ranked movie charts with genre filtering |
| 🎯 **Personalised Recommendations** | Top-n picks for any user via Item-CF or SVD |
| 🔍 **Similar Movies** | Find movies like one you love, with similarity scores |
| 📊 **Dataset Explorer** | Interactive charts: rating distribution, genre analysis, user activity |
| 📓 **Jupyter Notebook** | Full walkthrough with EDA, model training, and evaluation |

---

## 📊 Dataset

This project uses the [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) dataset, which contains:

- **100,000 ratings** (1–5 stars)
- **943 users**
- **1,682 movies**
- Collected by GroupLens Research

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context.
> *ACM Transactions on Interactive Intelligent Systems (TiiS)* 5, 4: 19:1–19:19.
> https://doi.org/10.1145/2827872

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **pandas** & **NumPy** — data manipulation
- **scikit-learn** — cosine similarity
- **scikit-surprise** — SVD matrix factorisation
- **Streamlit** — interactive web UI
- **Matplotlib** & **Seaborn** — visualisations
- **Jupyter** — notebook walkthrough

---

## 📝 License

This project is for educational purposes. The MovieLens dataset is provided by GroupLens Research under their [terms of use](https://grouplens.org/datasets/movielens/).
