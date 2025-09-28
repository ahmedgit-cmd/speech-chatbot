import streamlit as st
import speech_recognition as sr
import nltk
import string
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk

# Téléchargement des ressources nécessaires
nltk.download("punkt")
nltk.download("punkt_tab")  # <- c'est celui qui manque

# Télécharger les ressources NLTK si nécessaire
nltk.download('punkt')
nltk.download('stopwords')

# ===============================
# Prétraitement du fichier texte
# ===============================
with open("chatbot_text.txt", "r", encoding="utf8") as f:
    raw_text = f.read().lower()

sentences = nltk.sent_tokenize(raw_text)

def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

# ===============================
# Fonction pour obtenir la réponse
# ===============================
def get_response(user_input):
    sentences.append(user_input)
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf = vectorizer.fit_transform(sentences)
    similarity = cosine_similarity(tfidf[-1], tfidf[:-1])
    idx = similarity.argsort()[0][-1]
    sentences.pop()  # retirer la saisie utilisateur
    response = sentences[idx]
    if similarity[0][idx] == 0:
        return "Désolé, je n'ai pas compris."
    else:
        return response

# ===============================
# Fonction de transcription vocale
# ===============================
def transcribe_speech():
    r = sr.Recognizer()
    with sr.Microphone() as source:
        st.info("🎤 Parlez maintenant...")
        audio = r.listen(source)
        try:
            text = r.recognize_google(audio, language='fr-FR')
            st.success("✅ Transcription terminée !")
            return text
        except sr.UnknownValueError:
            st.error("❌ Je n'ai pas compris l'audio.")
            return ""
        except sr.RequestError as e:
            st.error(f"❌ Erreur API : {e}")
            return ""

# ===============================
# Interface Streamlit
# ===============================
st.title("🤖 Chatbot Vocal et Texte")

input_type = st.radio("Choisissez le type d'entrée :", ("Texte", "Vocal"))

if input_type == "Texte":
    user_input = st.text_input("Écrivez votre message :")
    if st.button("Envoyer"):
        if user_input:
            response = get_response(preprocess(user_input))
            st.text_area("Chatbot :", response, height=100)

elif input_type == "Vocal":
    if st.button("Parler maintenant"):
        user_input = transcribe_speech()
        if user_input:
            st.text("Vous : " + user_input)
            response = get_response(preprocess(user_input))
            st.text_area("Chatbot :", response, height=100)
