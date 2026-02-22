
import streamlit as st
import pandas as pd
import pickle
import re
import numpy as np
from collections import Counter
import textwrap

# NLP
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import emoji

# News API
from newsapi import NewsApiClient

# Visualization
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from wordcloud import WordCloud

# ═══════════════════════════════════════════════════════════════════
# PAGE CONFIGURATION
# ═══════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="X-Sentinel: AI Sentiment Analyzer",
    page_icon="🐦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1DA1F2;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #657786;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .stButton>button {
        width: 100%;
        background-color: #1DA1F2;
        color: white;
        font-weight: bold;
        border-radius: 10px;
        padding: 0.75rem;
    }
    .summary-box {
        background-color: #f7f9fa;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #1DA1F2;
        margin: 20px 0;
    }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════
# LOAD MODELS & DATA
# ═══════════════════════════════════════════════════════════════════

@st.cache_resource
def load_models():
    """Load trained models"""
    try:
        model = pickle.load(open('sentiment_model.pkl', 'rb'))
        vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))
        return model, vectorizer
    except:
        st.error("⚠️ Model files not found. Please ensure sentiment_model.pkl and vectorizer.pkl are in the same directory.")
        st.stop()

@st.cache_data
def load_twitter_data():
    """Load Twitter archive"""
    try:
        twitter_data = pd.read_csv(
            'training.1600000.processed.noemoticon.csv',
            encoding='ISO-8859-1',
            names=['target', 'id', 'date', 'flag', 'user', 'text']
        )
        return twitter_data
    except:
        st.warning("⚠️ Twitter archive not found. Using News API only.")
        return None

model, vectorizer = load_models()
twitter_data = load_twitter_data()

# ═══════════════════════════════════════════════════════════════════
# TEXT PREPROCESSING
# ═══════════════════════════════════════════════════════════════════

# Download NLTK data
try:
    stopwords.words('english')
except:
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)

lemmatizer = WordNetLemmatizer()
negation_words = {'not', 'no', 'nor', "don't", "won't", "isn't", "wasn't", "can't", "couldn't", "wouldn't", "didn't", "doesn't", "never"}
_STOPWORDS = set(stopwords.words('english')) - negation_words

EMOTICONS = {':)': 'happy', ':(': 'sad', ':D': 'very happy', '<3': 'love'}
ABBREVIATIONS = {"lol": "laughing", "omg": "oh my god", "wtf": "what the hell", "gr8": "great"}
SARCASM_PHRASES = {"yeah right": "disbelief", "oh great": "bad"}

def handle_sarcasm(text):
    text_lower = text.lower()
    for phrase, replacement in SARCASM_PHRASES.items():
        if phrase in text_lower:
            text_lower = text_lower.replace(phrase, replacement)
    return text_lower

def clean_tweet(content):
    if not isinstance(content, str) or not content:
        return ''

    content = handle_sarcasm(content)
    content = emoji.demojize(content, delimiters=(' ', ' '))
    content = re.sub(r'[_:]', ' ', content)

    for emoticon, meaning in EMOTICONS.items():
        content = content.replace(emoticon, f' {meaning} ')

    tokens_abbr = content.lower().split()
    content = ' '.join(ABBREVIATIONS.get(w, w) for w in tokens_abbr)

    content = re.sub(r'http\S+|www\S+', '', content)
    content = re.sub(r'@\w+', '', content)
    content = re.sub(r'#(\w+)', r'\1', content)
    content = re.sub(r'(.)\1{2,}', r'\1\1', content)
    content = re.sub(r'[^a-zA-Z\s]', '', content)

    tokens = content.lower().split()
    return ' '.join(lemmatizer.lemmatize(w) for w in tokens if w not in _STOPWORDS and len(w) > 1)

# ═══════════════════════════════════════════════════════════════════
# DATA FETCHING
# ═══════════════════════════════════════════════════════════════════

NEWS_API_KEY = "f5e128eef2ff4dc6aa42c4e9fc281ab7"

def fetch_news_data(query, max_articles=80):
    """Fetch news articles"""
    newsapi = NewsApiClient(api_key=NEWS_API_KEY)
    texts = []
    try:
        response = newsapi.get_everything(q=query, language='en', sort_by='publishedAt', page_size=max_articles)
        if response['status'] == 'ok':
            for article in response['articles']:
                text = article.get('title', '') + " " + (article.get('description') or '') + " " + (article.get('content') or '')
                if len(text) > 30:
                    texts.append(text)
    except:
        pass
    return texts

def fetch_tweets_offline(query, max_tweets=200):
    """Search Twitter archive"""
    if twitter_data is None:
        return []
    mask = twitter_data['text'].str.contains(query, case=False, na=False, regex=False)
    matched = twitter_data[mask]
    if len(matched) == 0:
        return []
    sample_size = min(max_tweets, len(matched))
    return matched.sample(n=sample_size, random_state=42)['text'].tolist()

# ═══════════════════════════════════════════════════════════════════
# ANALYSIS FUNCTIONS
# ═══════════════════════════════════════════════════════════════════

def extract_themes(texts):
    """Extract key themes"""
    full_text = ' '.join(texts).lower()
    words = full_text.split()
    phrases = []
    for i in range(len(words) - 1):
        if len(words[i]) > 3 and len(words[i+1]) > 3:
            phrases.append(f"{words[i]} {words[i+1]}")
    return Counter(phrases).most_common(10)

def generate_summary(data):
    """Generate detailed summary"""
    query = data['query']
    total = data['total_analyzed']
    score = data['sentiment_score']
    pos_pct = data['positive_pct']

    if pos_pct >= 70:
        sentiment_desc = "overwhelmingly positive"
    elif pos_pct >= 60:
        sentiment_desc = "largely positive"
    elif pos_pct >= 45:
        sentiment_desc = "mixed"
    else:
        sentiment_desc = "predominantly negative"

    summary = f"Public sentiment about **{query}** is {sentiment_desc}. "
    summary += f"Based on {total:,} analyzed texts, the sentiment score is {score}/5.0 stars ({pos_pct}% positive). "

    if 'pos_themes' in data and data['pos_themes']:
        top_pos = data['pos_themes'][0][0]
        summary += f"Supporters appreciate '{top_pos}'. "

    if 'neg_themes' in data and data['neg_themes']:
        top_neg = data['neg_themes'][0][0]
        summary += f"Critics mention '{top_neg}'. "

    return summary

def analyze_sentiment_streamlit(query, news_count=80, twitter_count=200):
    """Main analysis function"""
    with st.spinner('🔍 Collecting data...'):
        news_data = fetch_news_data(query, news_count)
        twitter_data_local = fetch_tweets_offline(query, twitter_count)

        all_texts = []
        all_texts.extend([(t, 'News') for t in news_data])
        all_texts.extend([(t, 'Twitter') for t in twitter_data_local])

        source_counts = {'News': len(news_data), 'Twitter': len(twitter_data_local)}
        total_collected = sum(source_counts.values())

        if total_collected < 10:
            st.error("❌ Insufficient data found. Try a more popular topic.")
            return None

    with st.spinner('🧠 Running AI analysis...'):
        results = []
        source_sentiments = {}

        for text, source in all_texts:
            cleaned = clean_tweet(text)
            if not cleaned or len(cleaned.strip()) < 5:
                continue

            vec = vectorizer.transform([cleaned])
            pred = model.predict(vec)[0]
            conf = max(model.predict_proba(vec)[0]) if hasattr(model, 'predict_proba') else None

            sentiment = 'Positive' if pred == 1 else 'Negative'
            results.append({'text': text, 'source': source, 'sentiment': sentiment, 'confidence': conf})

            if source not in source_sentiments:
                source_sentiments[source] = {'pos': 0, 'neg': 0}
            source_sentiments[source]['pos' if sentiment == 'Positive' else 'neg'] += 1

        df = pd.DataFrame(results)

        if len(df) == 0:
            st.error("❌ No valid data after processing.")
            return None

        total = len(df)
        pos_count = (df['sentiment'] == 'Positive').sum()
        pos_pct = round(pos_count / total * 100, 1)
        score = round(1 + (pos_pct / 100) * 4, 1)

        pos_texts = df[df['sentiment'] == 'Positive']['text'].tolist()
        neg_texts = df[df['sentiment'] == 'Negative']['text'].tolist()

        return {
            'query': query,
            'total_analyzed': total,
            'sentiment_score': score,
            'positive_count': pos_count,
            'negative_count': total - pos_count,
            'positive_pct': pos_pct,
            'source_counts': source_counts,
            'source_sentiments': source_sentiments,
            'dataframe': df,
            'pos_themes': extract_themes(pos_texts) if pos_texts else [],
            'neg_themes': extract_themes(neg_texts) if neg_texts else []
        }

# ═══════════════════════════════════════════════════════════════════
# MAIN APP
# ═══════════════════════════════════════════════════════════════════

# Header
st.markdown('<div class="main-header">🐦 X-Sentinel</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">AI-Powered Real-Time Sentiment Analysis</div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/000000/twitter.png", width=80)
    st.title("📊 Analysis Settings")

    query = st.text_input(
        "🔍 Enter Topic",
        placeholder="e.g., iPhone, Tesla, Climate Change",
        help="Enter any topic, product, person, or event"
    )

    with st.expander("⚙️ Advanced Settings"):
        news_count = st.slider("News Articles", 20, 100, 80)
        twitter_count = st.slider("Twitter Archive", 50, 300, 200)

    analyze_button = st.button("🚀 Analyze Sentiment", type="primary")

    st.markdown("---")
    st.markdown("### 📖 About")
    st.info(
        "X-Sentinel uses advanced AI to analyze public sentiment from "
        "news articles and social media. Get detailed insights beyond "
        "simple percentages."
    )

    st.markdown("### 🎯 Examples")
    examples = ["iPhone", "Tesla", "Climate Change", "AI", "Bitcoin"]
    for ex in examples:
        if st.button(ex, key=f"example_{ex}"):
            query = ex
            analyze_button = True

# Main content
if analyze_button and query:
    data = analyze_sentiment_streamlit(query, news_count, twitter_count)

    if data:
        # Metrics row
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Sentiment Score", f"{data['sentiment_score']}/5.0 ⭐")
        with col2:
            st.metric("Total Analyzed", f"{data['total_analyzed']:,}")
        with col3:
            st.metric("😊 Positive", f"{data['positive_pct']}%")
        with col4:
            st.metric("😠 Negative", f"{100-data['positive_pct']}%")

        # Summary
        st.markdown("### 📝 AI-Generated Summary")
        summary = generate_summary(data)
        st.markdown(f'<div class="summary-box">{summary}</div>', unsafe_allow_html=True)

        # Visualizations
        st.markdown("### 📊 Detailed Analysis")

        col1, col2 = st.columns(2)

        with col1:
            # Pie chart
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.pie(
                [data['positive_count'], data['negative_count']],
                labels=['😊 Positive', '😠 Negative'],
                colors=['#2ecc71', '#e74c3c'],
                autopct='%1.1f%%',
                startangle=90
            )
            ax.set_title('Sentiment Distribution')
            st.pyplot(fig)

        with col2:
            # Bar chart
            fig, ax = plt.subplots(figsize=(6, 4))
            sources = list(data['source_counts'].keys())
            counts = list(data['source_counts'].values())
            ax.bar(sources, counts, color=['#9b59b6', '#1abc9c'])
            ax.set_title('Data Sources')
            ax.set_ylabel('Number of Texts')
            for i, v in enumerate(counts):
                ax.text(i, v + 5, str(v), ha='center', fontweight='bold')
            st.pyplot(fig)

        # Themes
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### ✅ Top Positive Themes")
            if data['pos_themes']:
                for theme, count in data['pos_themes'][:5]:
                    st.markdown(f"- **{theme}** ({count} mentions)")
            else:
                st.info("No themes identified")

        with col2:
            st.markdown("#### ❌ Top Negative Themes")
            if data['neg_themes']:
                for theme, count in data['neg_themes'][:5]:
                    st.markdown(f"- **{theme}** ({count} mentions)")
            else:
                st.info("No themes identified")

        # Source breakdown
        st.markdown("### 📰 Sentiment by Source")
        for source, s in data['source_sentiments'].items():
            total_s = s['pos'] + s['neg']
            pos_s_pct = round(s['pos'] / total_s * 100, 1) if total_s > 0 else 0

            col1, col2, col3 = st.columns([2, 1, 1])
            with col1:
                st.write(f"**{source}**")
            with col2:
                st.progress(pos_s_pct / 100)
            with col3:
                st.write(f"{pos_s_pct}% positive")

else:
    # Welcome screen
    st.markdown("## 👋 Welcome!")
    st.markdown("""
    Enter a topic in the sidebar to get started. X-Sentinel will:

    1. 🔍 **Collect** real-time news and historical social media data
    2. 🧠 **Analyze** sentiment using advanced AI
    3. 📊 **Generate** detailed insights and professional summaries

    ### 🎯 Try These Topics:
    - **Products**: iPhone, Tesla Model 3, PlayStation 5
    - **Companies**: Apple, Google, Microsoft
    - **Events**: Super Bowl, Olympics, Climate Summit
    - **Topics**: Artificial Intelligence, Climate Change, Cryptocurrency
    """)

    st.info("💡 **Tip**: Use the examples in the sidebar for quick testing!")

# Footer
st.markdown("---")
st.markdown(
    '<div style="text-align: center; color: #657786;">Made with ❤️ using Streamlit | Powered by AI Sentiment Analysis</div>',
    unsafe_allow_html=True
)
