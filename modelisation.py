import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.combine import SMOTEENN
from scipy.stats import anderson, zscore
import joblib
import optuna
import time


def prepare_data():
    """Charge et prépare les données pour l'entraînement"""
    # Chargement des données
    X = pd.read_csv("churn-bigml-80.csv")
    y = pd.read_csv("churn-bigml-20.csv")

    # Conversion des types
    X["Churn"] = X["Churn"].astype(int)
    y["Churn"] = y["Churn"].astype(int)

    # Mapping des variables binaires
    X["International plan"] = X["International plan"].map({"No": 0, "Yes": 1})
    y["International plan"] = y["International plan"].map({"No": 0, "Yes": 1})
    X["Voice mail plan"] = X["Voice mail plan"].map({"No": 0, "Yes": 1})
    y["Voice mail plan"] = y["Voice mail plan"].map({"No": 0, "Yes": 1})

    # Encodage One-Hot
    encoder_state = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoder_area = OneHotEncoder(sparse_output=False, handle_unknown="ignore")

    encoded_states_X = encoder_state.fit_transform(X[["State"]])
    encoded_states_y = encoder_state.transform(y[["State"]])
    encoded_states_df_X = pd.DataFrame(
        encoded_states_X, columns=encoder_state.get_feature_names_out(["State"])
    )
    encoded_states_df_y = pd.DataFrame(
        encoded_states_y, columns=encoder_state.get_feature_names_out(["State"])
    )

    encoded_area_X = encoder_area.fit_transform(X[["Area code"]])
    encoded_area_y = encoder_area.transform(y[["Area code"]])
    encoded_area_df_X = pd.DataFrame(
        encoded_area_X, columns=encoder_area.get_feature_names_out(["Area code"])
    )
    encoded_area_df_y = pd.DataFrame(
        encoded_area_y, columns=encoder_area.get_feature_names_out(["Area code"])
    )

    # Reconstruction des DataFrames
    X = X.drop(["State", "Area code"], axis=1)
    y = y.drop(["State", "Area code"], axis=1)
    X = pd.concat([X, encoded_states_df_X, encoded_area_df_X], axis=1)
    y = pd.concat([y, encoded_states_df_y, encoded_area_df_y], axis=1)

    # Feature engineering
    X["Total calls"] = (
        X["Total day calls"]
        + X["Total eve calls"]
        + X["Total night calls"]
        + X["Total intl calls"]
    )
    X["Total charge"] = (
        X["Total day charge"]
        + X["Total eve charge"]
        + X["Total night charge"]
        + X["Total intl charge"]
    )
    X["CScalls Rate"] = X["Customer service calls"] / X["Account length"]

    y["Total calls"] = (
        y["Total day calls"]
        + y["Total eve calls"]
        + y["Total night calls"]
        + y["Total intl calls"]
    )
    y["Total charge"] = (
        y["Total day charge"]
        + y["Total eve charge"]
        + y["Total night charge"]
        + y["Total intl charge"]
    )
    y["CScalls Rate"] = y["Customer service calls"] / y["Account length"]

    # Suppression des colonnes corrélées
    correlated_columns = [
        "Total day minutes",
        "Total eve minutes",
        "Total night minutes",
        "Total intl minutes",
        "Voice mail plan",
    ]
    X.drop(correlated_columns, axis=1, inplace=True)
    y.drop(correlated_columns, axis=1, inplace=True)

    # Préparation des données pour l'entraînement
    X_train = X.drop(["Churn"], axis=1)
    y_train = X["Churn"]
    X_test = y.drop(["Churn"], axis=1)
    y_test = y["Churn"]

    # Rééchantillonnage avec SMOTEENN
    desired_ratio = 30 / 70
    smote_enn = SMOTEENN(sampling_strategy=desired_ratio, random_state=42)
    X_resampled, y_resampled = smote_enn.fit_resample(X_train, y_train)

    # Normalisation des données
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_resampled)
    X_test_scaled = scaler.transform(X_test)

    return (
        X_train_scaled,
        X_test_scaled,
        y_resampled,
        y_test,
        scaler,
        encoder_state,
        encoder_area,
    )


def train_model(X_train, y_train, model_type=""):
    """Entraîne un modèle de machine learning"""
    if model_type == "random_forest":
        model = RandomForestClassifier(
            n_estimators=250,
            max_depth=25,
            min_samples_split=15,
            min_samples_leaf=7,
            max_features=None,
            random_state=42,
        )
    elif model_type == "xgboost":
        model = XGBClassifier(
            n_estimators=150,
            learning_rate=0.014319674883945213,
            max_depth=10,
            min_child_weight=3,
            subsample=0.9993815446215235,
            colsample_bytree=0.9185894728369491,
            gamma=1.9937854420882333,
            random_state=42,
        )
    else:
        raise ValueError("Modèle non supporté. Choisir 'random_forest' ou 'xgboost'")

    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """
    Évalue les performances du modèle de classification
    avec des explications détaillées pour chaque métrique
    """

    # Prédictions
    y_pred = model.predict(X_test)

    print("=" * 70)
    print("EVALUATION DU MODELE DE CLASSIFICATION")
    print("=" * 70)

    # 1. ACCURACY - Précision globale
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n1. PRECISION GLOBALE (ACCURACY)")
    print(f"   Score : {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"   Interpretation : {accuracy*100:.1f}% des predictions sont correctes")
    print(f"   Calcul : (Predictions correctes) / (Total des predictions)")

    # 2. MATRICE DE CONFUSION
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    total = cm.sum()

    print(f"\n2. MATRICE DE CONFUSION")
    print(f"   Structure :")
    print(f"   +----------------+----------------+")
    print(f"   |                |   PREDICTIONS  |")
    print(f"   |                +--------+--------+")
    print(f"   |                |   NEG  |   POS  |")
    print(f"   +--------+-------+--------+--------+")
    print(f"   |        |  NEG  |   TN   |   FP   |")
    print(f"   |  REEL  +-------+--------+--------+")
    print(f"   |        |  POS  |   FN   |   TP   |")
    print(f"   +--------+-------+--------+--------+")

    print(f"\n   Valeurs :")
    print(
        f"   - Vrais Negatifs (TN) : {tn} (clients non churn correctement identifies)"
    )
    print(f"   - Faux Positifs (FP)  : {fp} (fausses alertes de churn)")
    print(f"   - Faux Negatifs (FN)  : {fn} (clients churn non detectes)")
    print(f"   - Vrais Positifs (TP) : {tp} (clients churn correctement detectes)")

    # 3. VISUALISATION MATRICE DE CONFUSION
    print(f"\n3. REPARTITION DES PREDICTIONS")
    max_bar = 30

    vn_percent = tn / total * 100
    vn_bar = "#" * int((tn / total) * max_bar)
    print(f"   Vrais Negatifs  [{vn_bar:<{max_bar}}] {tn} ({vn_percent:.1f}%)")

    fp_percent = fp / total * 100
    fp_bar = "X" * int((fp / total) * max_bar)
    print(f"   Faux Positifs   [{fp_bar:<{max_bar}}] {fp} ({fp_percent:.1f}%)")

    fn_percent = fn / total * 100
    fn_bar = "X" * int((fn / total) * max_bar)
    print(f"   Faux Negatifs   [{fn_bar:<{max_bar}}] {fn} ({fn_percent:.1f}%)")

    tp_percent = tp / total * 100
    tp_bar = "#" * int((tp / total) * max_bar)
    print(f"   Vrais Positifs  [{tp_bar:<{max_bar}}] {tp} ({tp_percent:.1f}%)")

    # 4. METRIQUES DETAILLEES PAR CLASSE
    report = classification_report(y_test, y_pred, output_dict=True)

    print(f"\n4. METRIQUES PAR CLASSE")
    print(f"   +------------+-----------+--------+----------+---------+")
    print(f"   |   Classe   | Precision | Rappel | F1-Score | Support |")
    print(f"   +------------+-----------+--------+----------+---------+")
    print(
        f"   | 0 (Stable) |   {report['0']['precision']:.4f}  | {report['0']['recall']:.4f} |  {report['0']['f1-score']:.4f}  |   {report['0']['support']:5}  |"
    )
    print(
        f"   | 1 (Churn)  |   {report['1']['precision']:.4f}  | {report['1']['recall']:.4f} |  {report['1']['f1-score']:.4f}  |   {report['1']['support']:5}  |"
    )
    print(f"   +------------+-----------+--------+----------+---------+")

    print(f"\n   Definitions :")
    print(f"   - Precision : Proportion de predictions positives correctes")
    print(f"   - Rappel    : Proportion de vrais positifs detectes")
    print(f"   - F1-Score  : Moyenne harmonique entre precision et rappel")

    # 5. INTERPRETATION BUSINESS
    print(f"\n5. ANALYSE BUSINESS")
    print(f"   - Clients fideles correctement identifies : {tn}")
    print(f"   - Clients a risque correctement detectes  : {tp}")
    print(f"   - Fausses alertes (couts inutiles)        : {fp}")
    print(f"   - Clients a risque manques (risque eleve) : {fn}")

    # Calcul du taux d'erreur par type
    fn_rate = fn / (fn + tp) * 100 if (fn + tp) > 0 else 0
    fp_rate = fp / (fp + tn) * 100 if (fp + tn) > 0 else 0

    print(f"\n   Taux d'erreur critique :")
    print(f"   - Taux de faux negatifs : {fn_rate:.1f}% (clients churn non detectes)")
    print(f"   - Taux de faux positifs : {fp_rate:.1f}% (fausses alertes)")

    # 6. METRIQUES AVANCEES (si disponible)
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
        roc_auc = roc_auc_score(y_test, y_proba)

        print(f"\n6. CAPACITE DISCRIMINATIVE (ROC AUC)")
        print(f"   Score : {roc_auc:.4f}")
        print(f"   Interpretation :")

        if roc_auc >= 0.9:
            level = "EXCELLENTE"
            explanation = "Le modele distingue tres bien les deux classes"
        elif roc_auc >= 0.8:
            level = "BONNE"
            explanation = "Le modele distingue bien les deux classes"
        elif roc_auc >= 0.7:
            level = "ACCEPTABLE"
            explanation = "Le modele distingue moderement les deux classes"
        else:
            level = "FAIBLE"
            explanation = "Le modele a du mal a distinguer les deux classes"

        print(f"   - Niveau : {level}")
        print(f"   - Signification : {explanation}")
        print(f"   - Echelle : 0.5 = aleatoire, 1.0 = parfait")

        # Visualisation ROC simplifiee
        print(f"\n   Courbe ROC (representation simplifiee) :")
        print(f"   Performance |{'':<25}| Perfection")
        print(f"   TPR         |#{'':<24}| 1.0")
        print(f"   (Sensibilite)| {'/' * 20}{'':<4}|")
        print(f"               |{'':<25}|")
        print(f"   Aleatoire   |{'-' * 25}| 0.5")
        print(f"               0.0{'':<22}1.0")
        print(f"                     FPR (1 - Specificite)")

    # 7. RECOMMANDATIONS
    print(f"\n7. RECOMMANDATIONS")

    if fn > fp:
        print(f"   PRIORITE : Reduire les faux negatifs")
        print(
            f"   - Les clients churn non detectes ({fn}) representent un risque business eleve"
        )
        print(
            f"   - Suggestions : Ajuster le seuil de classification ou ameliorer les features"
        )
    else:
        print(f"   PRIORITE : Reduire les faux positifs")
        print(
            f"   - Les fausses alertes ({fp}) generent des couts operationnels inutiles"
        )
        print(
            f"   - Suggestions : Reequilibrer le jeu d'entrainement ou reviser les features"
        )

    # Score global
    print(f"\n8. SCORE GLOBAL")
    overall_score = (
        accuracy + (roc_auc if hasattr(model, "predict_proba") else accuracy)
    ) / 2
    print(f"   Note : {overall_score:.3f}/1.0")

    if overall_score >= 0.95:
        evaluation = "EXCELLENT - Pret pour la production"
    elif overall_score >= 0.90:
        evaluation = "TRES BON - Peut etre deploye"
    elif overall_score >= 0.85:
        evaluation = "BON - Necessite quelques ameliorations"
    elif overall_score >= 0.80:
        evaluation = "ACCEPTABLE - Ameliorations recommandes"
    else:
        evaluation = "INSUFFISANT - Retravailler le modele"

    print(f"   Evaluation : {evaluation}")

    print(f"\n" + "=" * 70)
    print("FIN DE L'EVALUATION")
    print("=" * 70)

    return accuracy


def save_model(model, scaler, encoder_state, encoder_area, model_name="model"):
    """Sauvegarde le modèle et les préprocesseurs"""
    joblib.dump(model, f"{model_name}.pkl")
    joblib.dump(scaler, "scaler.pkl")
    joblib.dump(encoder_state, "encoder_state.pkl")
    joblib.dump(encoder_area, "encoder_area.pkl")
    print(f"Modèle et préprocesseurs sauvegardés avec succès!")


def load_model(model_name="model"):
    """Charge un modèle et ses préprocesseurs sauvegardés"""
    model = joblib.load(f"{model_name}.pkl")
    scaler = joblib.load("scaler.pkl")
    encoder_state = joblib.load("encoder_state.pkl")
    encoder_area = joblib.load("encoder_area.pkl")
    print("Modèle et préprocesseurs chargés avec succès!")
    return model, scaler, encoder_state, encoder_area