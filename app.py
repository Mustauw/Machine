import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Configuration de la page
st.set_page_config(page_title="Prédiction du Cancer du Sein", layout="wide", page_icon="🩺")

# Titre
st.title("🩺 Tableau de bord de Prédiction du Cancer du Sein")
st.markdown("""
Ce tableau de bord utilise un modèle d'apprentissage automatique (**Random Forest**) pré-entraîné pour prédire si une masse 
mammaire est Bénigne ou Maligne en fonction des caractéristiques cellulaires fournies. 
Ajustez les valeurs dans le panneau de gauche pour voir la prédiction s'actualiser en temps réel !
""")

@st.cache_resource
def load_assets():
    # Vérification de la présence des fichiers
    if not os.path.exists('model.pkl') or not os.path.exists('scaler.pkl') or not os.path.exists('feature_stats.pkl'):
        st.error("Les fichiers du modèle (model.pkl, scaler.pkl, feature_stats.pkl) sont introuvables. Veuillez d'abord exécuter train_model.py.")
        st.stop()
        
    model = joblib.load('model.pkl')
    scaler = joblib.load('scaler.pkl')
    feature_stats = joblib.load('feature_stats.pkl')
    return model, scaler, feature_stats

with st.spinner("Chargement de l'intelligence artificielle..."):
    rf_model, scaler, feature_stats = load_assets()

# Interface de sélection (Sidebar)
st.sidebar.header("🔬 Saisie des caractéristiques")
st.sidebar.write("Veuillez paramétrer les valeurs :")

# Création dynamique des sliders basée sur les statistiques (sans charger le CSV entier)
user_input = {}
for col in feature_stats.index:
    col_min = float(feature_stats.loc[col, 'min'])
    col_max = float(feature_stats.loc[col, 'max'])
    col_mean = float(feature_stats.loc[col, 'mean'])
    user_input[col] = st.sidebar.slider(
        label=col, 
        min_value=col_min, 
        max_value=col_max, 
        value=col_mean
    )

# Récupération au format DataFrame
user_df = pd.DataFrame([user_input])

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Détail des données saisies (Aperçu)")
    st.dataframe(user_df.T, use_container_width=True)

with col2:
    st.subheader("Diagnostic Prédit")
    # Prédiction en temps réel
    scaled_user_data = scaler.transform(user_df)
    prediction = rf_model.predict(scaled_user_data)
    pred_prob = rf_model.predict_proba(scaled_user_data)

    if prediction[0] == 1:
        st.error(f"**Diagnostic : MALIN** (Probabilité : {pred_prob[0][1]*100:.2f}%)", icon="🚨")
        st.markdown("🚨 *Cette donnée présente des caractéristiques d'une tumeur maligne selon le modèle.*")
    else:
        st.success(f"**Diagnostic : BÉNIN** (Probabilité : {pred_prob[0][0]*100:.2f}%)", icon="✅")
        st.markdown("✅ *Cette donnée présente des caractéristiques d'une tumeur bénigne selon le modèle.*")
        
    st.info("Le modèle utilisé est un modèle **Random Forest**, pré-entraîné avec les données originelles de The Breast Cancer Wisconsin Dataset.")

st.markdown("---")
st.markdown("*Note: Ceci est un modèle de démonstration de Machine Learning. Il ne s'agit en aucun cas d'un avis ou outil médical.*")
