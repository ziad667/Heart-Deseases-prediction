#%%writefile app.py

import streamlit as st
import numpy as np
import pickle
import os


def load_model_and_scaler(model_path="model.pkl", scaler_path="scaler.pkl"):
    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        st.error("Model or scaler file not found. Please ensure they are in the correct path.")
        return None, None
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    return model, scaler



def app():
    st.markdown(
        '''<style>
        .stApp {
            background-color:#E4E4E4 ; /* Light grey background for readability */
            padding: 20px;
            color: #000000;
        }
          .header {
            text-align: center;
            color: #4D1211;
            padding: 15px;
            border-radius: 10px;
        }

        .st-emotion-cache-12fmjuu{
            background-color: #4D1211;
            color: #4D1211; background-color: rgba(0, 0, 0, 0.4);
            donne moi un code  shadow pour la bare de navigation
        }

       .st-emotion-cache-0eu6p4el5{
        background-color: rgb(244 235 235 / 51%);
        margin-top:15px;

       }
        .result-box {
            font-size: 20px;
            font-weight: bold;
            text-align: center;
            margin-top: 20px;
        }
        .st.button{
            background-color: black;
            color : white;
            }
        label {
            color: #4D1211 !important;
            font-weight: bold !important;
            font-size: 17px !important;
        }

        </style>''',
        unsafe_allow_html=True
    )

    if "start" not in st.session_state:
        st.session_state.start = False

    if not st.session_state.start:
        st.markdown('<h1 style="text-align:center; color: #4D1211;">🩺 Prediction de possibilité de maladie du coeur</h1>', unsafe_allow_html=True)
        st.markdown('<p style="text-align:center; color : #000000">Notre plateforme vous aide à évaluer vos risque de maladies du coeur afin que vous preniez les précautions nécessaire et consultez un spécialiste</p>', unsafe_allow_html=True)


        col1, col2, col3 = st.columns([1,2,1])
        with col2:
            if st.button("Commencez", key="start_button"):
                st.session_state.start = True
    else:
        model, scaler = load_model_and_scaler()
        if model and scaler:
            st.markdown('<h1 style="text-align:center; color: #4D1211;">🩺 Prediction de possibilité de maladie du coeur</h1>', unsafe_allow_html=True)

            # User input fields
            age = st.number_input("Age", min_value=10, max_value=120, step=1)
            sex = st.selectbox("Sexe (0 = Femme, 1 = Homme)",[0, 1])
            cp = st.selectbox("Type de douleur thoracique", [0, 1, 2, 3])
            trestbps = st.number_input("Tension artérielle au repos (en mm Hg) (valeur normale : 90-120 mm Hg)", min_value=50, max_value=200, step=1)
            chol = st.number_input("Cholestérol sérique (en mg/dl) ", min_value=100, max_value=600, step=1)
            fbs = st.selectbox("Glycémie à jeun > 120 mg/dl (0 = Non, 1 = oui)", [0, 1])
            restecg = st.selectbox("Résultat de l'ECG au repos (0=normal)", [0, 1, 2])
            thalach = st.number_input("Fréquence cardiaque maximale atteinte ", min_value=50, max_value=250, step=1)
            exang = st.selectbox("Angine induite par l'effort (0 = Non, valeur normale)", [0, 1])
            oldpeak = st.number_input("Dépression du segment ST ", min_value=0.0, max_value=10.0, step=0.1)
            slope = st.selectbox("Pente du segment ST à l'effort (1 = Horizontale / Flat, normale)", [0, 1, 2])
            ca = st.selectbox("Nombre de vaisseaux principaux colorés à la fluoroscopie (0 = aucun, normal)", [0, 1, 2, 3, 4])
            thal = st.selectbox("Thalassémie (1 = normale)", [0, 1, 2, 3])

            if st.button("🔍 passer au diagnostique"):
                user_data = np.array([[age, 1 if sex == "Male" else 0, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]])
                try:
                    user_data_scaled = scaler.transform(user_data)
                    prediction = model.predict(user_data_scaled)[0]
                    result_color = "green" if prediction == 0 else "red"
                    result_text = "✅ Aucun risque détecté." if prediction == 0 else "⚠ Risque de maladie cardiaque détécté, veuillez consulter un spécialiste au plus vite."
                    st.toast(result_text, icon="⚕")
                    st.markdown(f'<div class="result-box" style="color:{result_color};">{result_text}</div>', unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"Error during prediction: {e}")

if __name__ == "__main__":
    app()
