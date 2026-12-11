import ast
import os
import pickle
import runpy
from concurrent.futures import ThreadPoolExecutor
from html import escape

import pandas as pd
import requests
import streamlit as st

QUICK_PICKS = ['Avatar', 'The Dark Knight Rises', 'Inception', 'Interstellar', 'Titanic']

st.set_page_config(page_title='Movie Recommender', page_icon='🎬', layout='wide')

CSS = """
<style>
.block-container { max-width: 1100px; padding-top: 3rem; }
.hero { text-align: center; margin-bottom: 0.5rem; }
.hero h1 { font-size: clamp(2rem, 5vw, 3rem); margin: 0; padding: 0; }
.hero h1 span { color: #ff4d5e; }
.hero p { color: #a9adbb; font-size: 1.05rem; margin-top: 0.5rem; }
.poster { width: 100%; aspect-ratio: 2 / 3; object-fit: cover; border-radius: 12px;
          display: block; box-shadow: 0 8px 24px rgba(0,0,0,0.45); }
.poster.empty { display: flex; align-items: center; justify-content: center;
                background: #1b1e29; color: #a9adbb; }
.card .poster { transition: transform 0.2s ease; }
.card:hover .poster { transform: translateY(-4px); }
.card-title { font-weight: 600; margin-top: 0.6rem; line-height: 1.3; height: 2.6em;
              overflow: hidden; display: -webkit-box; -webkit-line-clamp: 2;
              -webkit-box-orient: vertical; }
.meta { color: #a9adbb; font-size: 0.9rem; }
.star { color: #fbbf24; }
.chip { display: inline-block; border: 1px solid #343949; border-radius: 999px;
        padding: 2px 12px; margin: 0 6px 6px 0; font-size: 0.85rem; }
.picked-title { font-size: 1.7rem; font-weight: 700; line-height: 1.25; }
.overview { line-height: 1.6; margin-top: 0.75rem; color: #d5d8e0; }
@media (prefers-reduced-motion: reduce) { .card .poster { transition: none; } }
</style>
"""

@st.cache_data(show_spinner=False)
def fetch_poster_url(movie_id):
    # api.tmdb.org is used because api.themoviedb.org is blocked on some networks
    url = "https://api.tmdb.org/3/movie/{}?api_key={}&language=en-US".format(movie_id, st.secrets["TMDB_API_KEY"])
    response = requests.get(url, timeout=5)
    response.raise_for_status()
    poster_path = response.json()['poster_path']
    return "https://image.tmdb.org/t/p/w500" + poster_path if poster_path else None

def fetch_poster(movie_id):
    # errors are handled here so that a failed request is not cached
    try:
        return fetch_poster_url(movie_id)
    except Exception:
        return None

# load the model once, not on every click
@st.cache_resource(show_spinner='Loading movies... (the first launch takes a little longer)')
def load_data():
    # the model is too big for GitHub, so build it if it is not there (e.g. on a new server)
    if not (os.path.exists('model/movie_list.pkl') and os.path.exists('model/similarity.pkl')):
        runpy.run_path('build_model.py')
    with open('model/movie_list.pkl', 'rb') as f:
        movies = pickle.load(f).reset_index(drop=True)
    with open('model/similarity.pkl', 'rb') as f:
        similarity = pickle.load(f)
    info = pd.read_csv('tmdb_5000_movies.csv').set_index('id')
    return movies, similarity, info

def details(index):
    row = info.loc[movies.at[index, 'movie_id']]
    date = row['release_date']
    return {
        'title': movies.at[index, 'title'],
        'year': str(date)[:4] if pd.notna(date) else '',
        'rating': row['vote_average'],
        'genres': [g['name'] for g in ast.literal_eval(row['genres'])],
        'overview': row['overview'] if pd.notna(row['overview']) else '',
    }

@st.cache_data(show_spinner=False)
def search_labels():
    # built once; the year tells apart movies that share a title
    dates = movies['movie_id'].map(info['release_date'])
    return [f"{title} ({str(date)[:4]})" if pd.notna(date) else title
            for title, date in zip(movies['title'], dates)]

def recommend(index, count=5):
    order = (-similarity[index]).argsort(kind='stable')
    return [int(i) for i in order if i != index][:count]

def poster_html(url, title):
    if url:
        return f'<img class="poster" src="{url}" alt="Poster of {escape(title)}">'
    return '<div class="poster empty">No poster</div>'

def meta_html(movie):
    return f'<span class="star">★</span> {movie["rating"]:.1f} &nbsp;·&nbsp; {movie["year"]}'

def select_movie(index):
    st.session_state.movie = index


st.html(CSS)
st.html('<div class="hero"><h1>Movie <span>Recommender</span></h1>'
        '<p>Pick a movie you love and find five more like it.</p></div>')

movies, similarity, info = load_data()

labels = search_labels()
selected = st.selectbox(
    'Search for a movie',
    range(len(movies)),
    index=None,
    format_func=labels.__getitem__,
    placeholder='Start typing a title, e.g. Inception',
    key='movie',
)

if selected is None:
    st.caption('Or try one of these:')
    for column, title in zip(st.columns(len(QUICK_PICKS)), QUICK_PICKS):
        matches = movies.index[movies['title'] == title]
        if len(matches):
            column.button(title, on_click=select_movie, args=(int(matches[0]),),
                          use_container_width=True)
    st.stop()

results = recommend(selected)
with st.spinner('Finding movies...'):
    # fetch all posters at the same time
    with ThreadPoolExecutor(max_workers=6) as pool:
        ids = [int(movies.at[i, 'movie_id']) for i in [selected] + results]
        posters = list(pool.map(fetch_poster, ids))

# the movie that was searched for
movie = details(selected)
st.write('')
left, right = st.columns([1, 3], gap='large')
with left:
    st.html(poster_html(posters[0], movie['title']))
with right:
    chips = ''.join(f'<span class="chip">{escape(g)}</span>' for g in movie['genres'])
    st.html(f'<div class="picked-title">{escape(movie["title"])}</div>'
            f'<div class="meta">{meta_html(movie)}</div>'
            f'<div style="margin-top:0.75rem">{chips}</div>'
            f'<div class="overview">{escape(movie["overview"])}</div>')

# recommendations
st.subheader('You might also like')
for column, index, poster in zip(st.columns(len(results)), results, posters[1:]):
    item = details(index)
    with column:
        st.html(f'<div class="card">{poster_html(poster, item["title"])}'
                f'<div class="card-title">{escape(item["title"])}</div>'
                f'<div class="meta">{meta_html(item)}</div></div>')
        st.button('More like this', key=f'more_{index}', on_click=select_movie,
                  args=(index,), use_container_width=True)
