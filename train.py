# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
# Instead of importing TfidfTransformer from sklearn.preprocessing, import it from sklearn.feature_extraction.text
#from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle

# 1. Chargement des données
df = pd.read_csv("E:/projets dev/projets machine learning/heartDesease-main/heart.csv")
df

# 2. Exploration des données
print(df.head())
print(df.info())
print(df.describe())


X = df.drop(columns=['target'])
y = df['target']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)  

# Initialisation des modèles
models = {
    "Naïve Bayes": GaussianNB(),
    "ID3 (Arbre de Décision)": DecisionTreeClassifier(criterion="entropy", random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Régression Logistique": LogisticRegression(random_state=42),
    "Arbre de Décision": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": SVC(kernel='rbf', random_state=42)
}

# Entraînement et évaluation des modèles
def evaluate_models(models, X_train, X_test, y_train, y_test):
    results = {}
    best_model = None
    best_accuracy = 0

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        print(f"\n{name} - Accuracy: {accuracy:.4f}")
        print(classification_report(y_test, y_pred))

        # Matrice de confusion
        plt.figure(figsize=(5,4))
        sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
        plt.title(f"Matrice de confusion - {name}")
        plt.xlabel("Prédit")
        plt.ylabel("Réel")
        plt.show()

        results[name] = accuracy

        # Sauvegarde du meilleur modèle
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model

    return best_model, results

best_model, results = evaluate_models(models, X_train, X_test, y_train, y_test)


# Sauvegarde du meilleur modèle
if best_model is not None:
    with open("E:/projets dev/projets machine learning/heartDesease-main/model.pkl", "wb") as f:
        pickle.dump(best_model, f)
    with open("E:/projets dev/projets machine learning/heartDesease-main/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    
    print("✅ Modèle, scaler sont enregistrés dans ton dossier avec succès !")
    print(f'le meuilleur modèle choisi pour effectué la prédiction est',{best_model})
else:
    print("❌ Aucun modèle valide trouvé.")


# Sélectionner un exemple du dataset de test
sample = X_test[0].reshape(1, -1)  
true_label = y_test.iloc[0]  

# Choisir un modèle, par exemple la Régression Logistique
chosen_model = best_model  # Remplace par un autre modèle si besoin



#  la prédiction
predicted_label = chosen_model.predict(sample)[0]

print(f"Vraie étiquette : {true_label}")
print(f"Prédiction du modèle : {predicted_label}")


# Charger model,scaler
with open("model.pkl", "rb") as f:
    loaded_model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    loaded_scaler = pickle.load(f)

# test avec une nouvelle donnée 
new_data = np.array([[63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1]])
new_data_scaled = loaded_scaler.transform(new_data)
predicted_label = loaded_model.predict(new_data_scaled)[0]

print(f"🩺 Prédiction : {'Maladie cardiaque' if predicted_label == 1 else 'Pas de maladie cardiaque'}")


# Define new_data with sample values for prediction
new_data = [[63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1]]  # Example data

# Créer un DataFrame avec les noms de colonnes correspondants
new_data_df = pd.DataFrame(new_data, columns=df.drop(columns=['target']).columns)

# Scale the new data using the same scaler used for training data
new_data_scaled = scaler.transform(new_data_df) # This line is added to scale the new data

# Faire une prédiction
predicted_label = chosen_model.predict(new_data_scaled)[0]

print(f"Prédiction du modèle : {'Maladie cardiaque' if predicted_label == 1 else 'Pas de maladie cardiaque'}")


print("Données de test sélectionnées :")
print(X_test[0])  # Accéder à la première ligne du tableau numpy
print(f"Vraie étiquette : {true_label}")

print(f"Valeur de target pour la première ligne du dataset : {df.iloc[0]['target']}")
