# 🎬 Movie Recommender System

Pick a movie you love and get five similar ones, with posters, ratings and genres.

**[▶ Try the live demo](https://movie-recommender-syk.streamlit.app/)**

## Features

- Type-to-search across 4,800+ movies
- Five recommendations for any movie
- Details for the selected movie: poster, rating, year, genres and overview
- "More like this" button to keep exploring
- Posters fetched live from the TMDB API

## How It Works

This is a **content-based** recommender: it compares the movies themselves rather than user ratings.

1. Merge the TMDB movies and credits datasets
2. Combine each movie's overview, genres, keywords, top 3 actors and director into a set of tags
3. Convert the tags into word-count vectors with `CountVectorizer` (5,000 words)
4. Measure how alike two movies are using **cosine similarity**
5. Show the five closest matches

## Tech Stack

- **Language:** Python
- **Data and ML:** pandas, NumPy, scikit-learn
- **Web app:** Streamlit
- **API:** TMDB

## Run It Locally

1. Clone the repository

   ```bash
   git clone https://github.com/Shrivardhan2075/movie-recommender.git
   cd movie-recommender
   ```

2. Install the dependencies

   ```bash
   pip install -r requirements.txt
   ```

3. Get a free API key from [TMDB](https://www.themoviedb.org/settings/api). Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add your key:

   ```toml
   TMDB_API_KEY = "your_key_here"
   ```

4. Start the app

   ```bash
   streamlit run app.py
   ```

   The first launch takes a little longer because it builds the model.

## Project Structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit web app |
| `build_model.py` | Builds the similarity model from the datasets |
| `notebook86c26b4f17.ipynb` | Notebook where the model was developed |
| `tmdb_5000_movies.csv` | Movie details |
| `tmdb_5000_credits.csv` | Cast and crew |

## Future Improvements

- Add newer releases (the current dataset goes up to about 2017)
- Filter recommendations by genre, year or rating

## Acknowledgements

Data from the [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata). This product uses the TMDB API but is not endorsed or certified by TMDB.