import ast, os, pickle
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies = pd.read_csv('tmdb_5000_movies.csv')
credits = pd.read_csv('tmdb_5000_credits.csv')
movies = movies.merge(credits, on='title')
movies = movies[['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']].dropna()

def names(text):
    return [i['name'] for i in ast.literal_eval(text)]

def directors(text):
    return [i['name'] for i in ast.literal_eval(text) if i['job'] == 'Director']

movies['genres'] = movies['genres'].apply(names)
movies['keywords'] = movies['keywords'].apply(names)
movies['cast'] = movies['cast'].apply(names).apply(lambda x: x[:3])
movies['crew'] = movies['crew'].apply(directors)
for col in ['genres', 'keywords', 'cast', 'crew']:
    movies[col] = movies[col].apply(lambda x: [n.replace(' ', '') for n in x])

movies['tags'] = (movies['overview'].str.split() + movies['genres'] + movies['keywords']
                  + movies['cast'] + movies['crew']).apply(' '.join)
new = movies[['movie_id', 'title', 'tags']].reset_index(drop=True)

vectors = CountVectorizer(max_features=5000, stop_words='english').fit_transform(new['tags'])
similarity = cosine_similarity(vectors)

os.makedirs('model', exist_ok=True)
pickle.dump(new, open('model/movie_list.pkl', 'wb'))
pickle.dump(similarity, open('model/similarity.pkl', 'wb'))
print('Saved model for', len(new), 'movies')
