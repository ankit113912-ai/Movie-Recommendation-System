import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import requests

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="centered"
)

@st.cache_data
def load_data():
    return pd.read_csv("processed_movies.csv")

@st.cache_resource
def create_similarity_matrix(data):
    tfidf = TfidfVectorizer(
        max_features=5000,
        stop_words="english"
    )

    tfidf_matrix = tfidf.fit_transform(data["tags"])
    similarity_matrix = cosine_similarity(tfidf_matrix)

    return similarity_matrix

movies = load_data()
similarity_matrix = create_similarity_matrix(movies)

def recommend_movies(movie_title, top_n=5):

    if movie_title not in movies["title"].values:
        return []

    movie_index = movies[
        movies["title"] == movie_title
    ].index[0]

    similarity_scores = list(
        enumerate(similarity_matrix[movie_index])
    )

    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    similar_movies = similarity_scores[1:top_n + 1]

    recommendations = []

    for index, score in similar_movies:
        recommendations.append({
            "title": movies.iloc[index]["title"],
            "similarity": round(float(score), 3)
        })

    return recommendations


# Custom CSS
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #10101c, #17172b);
    color: white;
}

.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: #ffffff;
}

.subtitle {
    text-align: center;
    color: #b8b8cc;
    font-size: 17px;
    margin-bottom: 35px;
}

.movie-card {
    background: #25253a;
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #393954;
    margin-bottom: 12px;
}

.movie-name {
    color: #ffffff;
    font-size: 19px;
    font-weight: bold;
}

.score {
    color: #a78bfa;
    font-size: 14px;
}

.stButton button {
    background: #7c3aed;
    color: white;
    border: none;
    border-radius: 10px;
    height: 45px;
    font-weight: bold;
    width: 100%;
}

.stButton button:hover {
    background: #6d28d9;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# Header
st.markdown(
    '<div class="main-title">🎬 CineMatch</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Discover your next favourite movie through AI-powered recommendations.'
    '</div>',
    unsafe_allow_html=True
)


# Search section
st.subheader("Find Similar Movies")

movie_name = st.text_input(
    "Movie Name",
    placeholder="Example: Avatar"
)

if st.button("✨ Find Recommendations"):

    if movie_name.strip():

        recommendations = recommend_movies(movie_name.strip())

        if recommendations:

            st.success(f"Movies similar to {movie_name}")

            for movie in recommendations:

                st.markdown(
                    f"""
                    <div class="movie-card">
                        <div class="movie-name">
                            🎥 {movie['title']}
                        </div>
                        <div class="score">
                            Similarity Score: {movie['similarity']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        else:
            st.error("Movie not found! Try another movie title.")

    else:
        st.warning("Please enter a movie name.")


