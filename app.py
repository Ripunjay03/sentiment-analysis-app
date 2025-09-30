import streamlit as st
import pandas as pd
import numpy as np
import re
import string
import hashlib
import os
import json
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import altair as alt

st.set_page_config(page_title="Twitter Sentiment Analysis", layout="centered")

# --- Authentication Functions ---
USERS_FILE = 'users.json'

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def load_users():
    if not os.path.exists(USERS_FILE):
        # Create default user
        default_users = {'admin': hash_password('admin')}
        save_users(default_users)
        return default_users
    with open(USERS_FILE, 'r') as f:
        return json.load(f)

def save_users(users):
    with open(USERS_FILE, 'w') as f:
        json.dump(users, f)

def signup(username, password):
    users = load_users()
    if username in users:
        return False, 'Username already exists.'
    users[username] = hash_password(password)
    save_users(users)
    return True, 'Signup successful! Please log in.'

def login(username, password):
    users = load_users()
    if username not in users:
        return False, 'User not found.'
    if users[username] != hash_password(password):
        return False, 'Incorrect password.'
    return True, 'Login successful.'

def logout():
    st.session_state['authenticated'] = False
    st.session_state['username'] = ''

# --- Helper Functions ---

# Simple preprocessing (original): no stopword removal or lemmatization
def preprocess_text(text):
    text = re.sub(r"http\S+", "", text)  # Remove URLs
    text = re.sub(r"@[A-Za-z0-9_]+", "", text)  # Remove mentions
    text = re.sub(r"#[A-Za-z0-9_]+", "", text)  # Remove hashtags
    text = text.lower()  # Lowercase
    text = text.translate(str.maketrans('', '', string.punctuation))  # Remove punctuation
    text = text.strip()
    return text

@st.cache_data(show_spinner=False)
def load_data():
    # Try to load training data, fallback to validation if not found
    try:
        df = pd.read_csv('twitter_training.csv', header=None)
    except FileNotFoundError:
        df = pd.read_csv('twitter_validation.csv', header=None)
    # If 4 columns, assume format: id, entity, sentiment, text
    if df.shape[1] == 4:
        df.columns = ['id', 'entity', 'sentiment', 'text']
    elif df.shape[1] == 3:
        df.columns = ['entity', 'sentiment', 'text']
    else:
        st.error('Unexpected CSV format.')
    return df

# --- Load and preprocess data ---
df = load_data()
df['text_clean'] = df['text'].astype(str).apply(preprocess_text)

# Only keep rows with valid sentiment labels
valid_labels = ['Positive', 'Negative', 'Neutral']
df = df[df['sentiment'].str.capitalize().isin(valid_labels)]
df['sentiment'] = df['sentiment'].str.capitalize()

# --- Split data ---
X = df['text_clean']
y = df['sentiment']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# --- Vectorization (tuned for short texts) ---
vectorizer = TfidfVectorizer(max_features=7000, ngram_range=(1,3), min_df=1, max_df=0.9)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# --- Model Training (Logistic Regression) ---
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

# --- Model Evaluation ---
y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)

# --- Session State for Auth ---
if 'authenticated' not in st.session_state:
    st.session_state['authenticated'] = False
    st.session_state['username'] = ''

# --- Auth UI ---
def auth_ui():
    st.title('Login or Signup')
    tab1, tab2 = st.tabs(["Login", "Signup"])
    with tab1:
        login_username = st.text_input('Username', key='login_user')
        login_password = st.text_input('Password', type='password', key='login_pass')
        if st.button('Login'):
            ok, msg = login(login_username, login_password)
            if ok:
                st.session_state['authenticated'] = True
                st.session_state['username'] = login_username
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)
    with tab2:
        signup_username = st.text_input('New Username', key='signup_user')
        signup_password = st.text_input('New Password', type='password', key='signup_pass')
        if st.button('Signup'):
            ok, msg = signup(signup_username, signup_password)
            if ok:
                st.success(msg)
            else:
                st.error(msg)

# --- Main App Wrapper ---
def main_app():
    st.title("Twitter Sentiment Analysis App")
    st.sidebar.header("Options")
    st.sidebar.write(f"Logged in as: **{st.session_state['username']}**")
    if st.sidebar.button("Logout"):
        logout()
        st.success("Logged out.")
        st.rerun()

    view_dataset = st.sidebar.button("View Dataset")
    st.sidebar.write(f"Model accuracy: **{accuracy:.2%}**")

    # Main area: show dataset if button is clicked
    if 'show_dataset' not in st.session_state:
        st.session_state['show_dataset'] = False

    if view_dataset:
        st.session_state['show_dataset'] = True

    if st.session_state['show_dataset']:
        st.write("## Full Dataset")
        st.dataframe(df[['text', 'sentiment']], use_container_width=True)
        csv = df[['text', 'sentiment']].to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Download Dataset as CSV",
            data=csv,
            file_name="twitter_dataset.csv",
            mime="text/csv"
        )

        st.write("### Modify Dataset")

        # Track which form is open
        if 'form_open' not in st.session_state:
            st.session_state['form_open'] = None

        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("Add Row"):
                st.session_state['form_open'] = 'add'
        with col2:
            if st.button("Edit Row"):
                st.session_state['form_open'] = 'edit'
        with col3:
            if st.button("Delete Row"):
                st.session_state['form_open'] = 'delete'

        # Add Row Form
        if st.session_state['form_open'] == 'add':
            with st.form("add_row_form"):
                new_text = st.text_input("New Text")
                new_sentiment = st.selectbox("Sentiment", ["Positive", "Negative", "Neutral"])
                submitted = st.form_submit_button("Add")
                close = st.form_submit_button("Close")
                if submitted and new_text:
                    df.loc[len(df)] = [None, None, new_sentiment, new_text] if 'id' in df.columns else [None, new_sentiment, new_text]
                    st.success("Row added! Reload the app to see changes.")
                if close:
                    st.session_state['form_open'] = None

        # Edit Row Form
        if st.session_state['form_open'] == 'edit':
            with st.form("edit_row_form"):
                row_idx = st.number_input("Row index to edit", min_value=0, max_value=len(df)-1, step=1)
                edit_text = st.text_input("New Text", value=str(df.iloc[row_idx]['text']))
                edit_sentiment = st.selectbox("New Sentiment", ["Positive", "Negative", "Neutral"], index=["Positive", "Negative", "Neutral"].index(df.iloc[row_idx]['sentiment']))
                submitted = st.form_submit_button("Edit")
                close = st.form_submit_button("Close")
                if submitted:
                    df.at[row_idx, 'text'] = edit_text
                    df.at[row_idx, 'sentiment'] = edit_sentiment
                    st.success("Row edited! Reload the app to see changes.")
                if close:
                    st.session_state['form_open'] = None

        # Delete Row Form
        if st.session_state['form_open'] == 'delete':
            with st.form("delete_row_form"):
                del_idx = st.number_input("Row index to delete", min_value=0, max_value=len(df)-1, step=1)
                submitted = st.form_submit_button("Delete")
                close = st.form_submit_button("Close")
                if submitted:
                    df.drop(del_idx, inplace=True)
                    df.reset_index(drop=True, inplace=True)
                    st.success("Row deleted! Reload the app to see changes.")
                if close:
                    st.session_state['form_open'] = None

        if st.button("Close Dataset"):
            st.session_state['show_dataset'] = False

    # Main input
    st.write("Enter one or more tweets (comma or line separated):")
    user_input = st.text_area("Tweets", height=120)

    if st.button("Classify Sentiment"):
        if not user_input.strip():
            st.warning("Please enter at least one tweet.")
        else:
            # Split input into tweets
            tweets = [t.strip() for t in re.split(r'[\n,]', user_input) if t.strip()]
            tweets_clean = [preprocess_text(t) for t in tweets]
            tweets_vec = vectorizer.transform(tweets_clean)
            preds = model.predict(tweets_vec)
            result_df = pd.DataFrame({
                'Tweet': tweets,
                'Predicted Sentiment': preds
            })
            st.write("### Predictions")
            st.dataframe(result_df, use_container_width=True)
            # Bar chart with different colors for sentiments using Altair
            st.write("### Sentiment Distribution")
            sentiment_counts = result_df['Predicted Sentiment'].value_counts().reset_index()
            sentiment_counts.columns = ['Sentiment', 'Count']
            chart = alt.Chart(sentiment_counts).mark_bar().encode(
                x='Sentiment',
                y='Count',
                color=alt.Color('Sentiment', scale=alt.Scale(domain=['Positive', 'Negative', 'Neutral'],
                                                            range=['#2ca02c', '#d62728', '#1f77b4'])),
                tooltip=['Sentiment', 'Count']
            ).properties(width=600)
            st.altair_chart(chart, use_container_width=True)
    else:
        st.info("Enter tweets and click 'Classify Sentiment' to see results.")

# --- Auth Gate ---
if not st.session_state['authenticated']:
    auth_ui()
else:
    main_app()
