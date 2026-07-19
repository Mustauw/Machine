import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib

def main():
    print("Chargement des données...")
    df = pd.read_csv('Breast_cancer_dataset.csv')
    
    if 'Unnamed: 32' in df.columns:
        df = df.drop('Unnamed: 32', axis=1)
    if 'id' in df.columns:
        df = df.drop('id', axis=1)
    
    # M=1 (Malin), B=0 (Bénin)
    df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})
    
    X = df.drop('diagnosis', axis=1)
    y = df['diagnosis']

    print("Normalisation (Scaling) des caractéristiques...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("Entraînement du modèle Random Forest...")
    # Paramètres robustes similaires au best estimator du script d'origine
    rf_model = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42)
    rf_model.fit(X_scaled, y)
    
    print("Sauvegarde du modèle et du normalisateur (StandardScaler)...")
    joblib.dump(rf_model, 'model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    
    # Afin de pouvoir générer dynamiquement l'interface Streamlit avec les min/max
    # nous allons sauvegarder l'en-tête du dataframe avec ses stats de base.
    feature_stats = X.describe().T[['min', 'max', 'mean']]
    joblib.dump(feature_stats, 'feature_stats.pkl')
    
    print("Terminé avec succès. Fichiers .pkl générés dans le dossier.")

if __name__ == "__main__":
    main()
