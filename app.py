import streamlit as st
import pandas as pd
import kagglehub
import re
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet, stopwords
from collections import defaultdict, Counter
import math
from math import log

# Configure page
st.set_page_config(page_title="Wuzzuf Job Search Engine", page_icon="🔍", layout="wide")

# Custom CSS for styling
st.markdown("""
<style>
    .job-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 15px;
        border-left: 5px solid #0056b3;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .job-title {
        color: #0056b3;
        margin-top: 0;
        font-size: 1.4rem;
    }
    .job-company {
        font-weight: bold;
        color: #333;
    }
    .job-meta {
        color: #666;
        font-size: 0.9rem;
        margin-bottom: 10px;
    }
    .job-score {
        float: right;
        background-color: #e9ecef;
        padding: 5px 10px;
        border-radius: 20px;
        font-size: 0.8rem;
        color: #495057;
    }
    .dark-theme .job-card {
        background-color: #2b2b2b;
        border-left: 5px solid #4da3ff;
    }
    .dark-theme .job-title {
        color: #4da3ff;
    }
    .dark-theme .job-company {
        color: #ddd;
    }
    .dark-theme .job-meta {
        color: #aaa;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Initializing NLP tools...")
def init_nltk():
    nltk.download('wordnet')
    nltk.download('omw-1.4')
    nltk.download('punkt')
    nltk.download('punkt_tab')
    nltk.download('averaged_perceptron_tagger')
    nltk.download('averaged_perceptron_tagger_eng')
    nltk.download('stopwords')
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    return lemmatizer, stop_words

lemmatizer, STOP_WORDS = init_nltk()

def get_wordnet_pos(word):
    """Map POS tag to first character lemmatize() accepts"""
    tag = nltk.pos_tag([word])[0][1][0].upper()
    tag_dict = {"J": wordnet.ADJ,
                "N": wordnet.NOUN,
                "V": wordnet.VERB,
                "R": wordnet.ADV}
    return tag_dict.get(tag, wordnet.NOUN) 

def preprocess_ultimate(text, keep_numbers=True, keep_tech_symbols=True):
    text = str(text).lower()
    
    if keep_tech_symbols:
        text = re.sub(r'[^a-z0-9\s\+\#\.]', ' ', text)
    else:
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
        
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = text.split()
    
    if not keep_numbers:
        tokens = [t for t in tokens if not t.isdigit()]
        
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) >= 2]
    tokens = [lemmatizer.lemmatize(t, get_wordnet_pos(t)) for t in tokens]
    
    return tokens

@st.cache_data(show_spinner="Loading dataset...")
def load_data():
    path = kagglehub.dataset_download("ahmedhazemelabady/wuzzuf-job-listings-dataset-egypt-january-2025")
    df = pd.read_csv(path + "/Cleaned_Wuzzuf_Jobs.csv")
    
    # Fill NA values to prevent issues during concatenation
    df.fillna('', inplace=True)
    
    df['combined_text'] = (
        df['name'] + " " +
        df['company'] + " " +
        df['location'] + " " +
        df['type'] + " " +
        df['job category']
    )
    
    return df

@st.cache_data(show_spinner="Building index... (this may take a minute)")
def build_index(df):
    # Preprocess all documents
    df['tokens'] = df['combined_text'].apply(
        preprocess_ultimate,
        keep_numbers=False,
        keep_tech_symbols=True
    )
    
    inverted_index = defaultdict(list)
    doc_freq = defaultdict(int)  
    N = len(df)

    for doc_id, row in df.iterrows():
        tokens = row['tokens']
        term_counts = Counter(tokens)
        
        for term, tf in term_counts.items():
            inverted_index[term].append((doc_id, tf))
        
        for term in term_counts.keys():
            doc_freq[term] += 1

    return inverted_index, doc_freq, N, df

# Load components
with st.spinner("Preparing the Search Engine..."):
    df_raw = load_data()
    inverted_index, document_frequency, N, df = build_index(df_raw)

def search(query, top_k=10):
    query_tokens = preprocess_ultimate(query, keep_numbers=False, keep_tech_symbols=True)
    scores = defaultdict(float)
    
    for term in query_tokens:
        if term in inverted_index:
            df_term = document_frequency[term]
            idf = log(N / df_term)
            for docID, tf in inverted_index[term]:
                scores[docID] += tf * idf
    
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    
    if not ranked:
        return pd.DataFrame()
        
    doc_ids = [doc_id for doc_id, score in ranked]
    score_map = {doc_id: score for doc_id, score in ranked}
    
    results_df = df.loc[doc_ids, ['name', 'company', 'location', 'type', 'job category']].copy()
    results_df['score'] = results_df.index.map(score_map)
    results_df = results_df.sort_values('score', ascending=False)
    
    return results_df


# --- User Interface ---

st.title("🔍 Wuzzuf Job Search Engine")
st.markdown("Search for jobs across Egypt using our TF-IDF powered Information Retrieval system.")

# Sidebar
st.sidebar.header("Search Settings")
top_k = st.sidebar.slider("Number of results to show", min_value=5, max_value=50, value=10)

st.sidebar.markdown("---")
st.sidebar.subheader("About")
st.sidebar.info(
    "This system uses an inverted index and TF-IDF scoring to find the most relevant job "
    "postings from the Wuzzuf dataset. The dataset and index are loaded once and cached "
    "for lightning-fast queries."
)

# Search Bar
query = st.text_input("Enter your search query (e.g., 'Python Data Scientist Cairo')", "")

if query:
    with st.spinner(f"Searching for '{query}'..."):
        results = search(query, top_k=top_k)
        
    if results.empty:
        st.warning(f"No results found for '{query}'. Try different keywords.")
    else:
        st.success(f"Found top {len(results)} results in {N} documents")
        
        # Display results nicely
        for _, row in results.iterrows():
            st.markdown(f"""
                <div class="job-card">
                    <span class="job-score">Score: {row['score']:.2f}</span>
                    <h3 class="job-title">{row['name']}</h3>
                    <div class="job-company">🏢 {row['company']}</div>
                    <div class="job-meta">
                        📍 {row['location']} &nbsp; | &nbsp; 💼 {row['type']} &nbsp; | &nbsp; 🏷️ {row['job category']}
                    </div>
                </div>
            """, unsafe_allow_html=True)
