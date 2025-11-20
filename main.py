from modelisation import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def main():
    """Fonction principale pour exécuter le pipeline complet"""
    print("=== DÉBUT DU PIPELINE ML ===")

    # Étape 1: Préparation des données
    print("\n1. Préparation des données...")
    (
        X_train_scaled,
        X_test_scaled,
        y_resampled,
        y_test,
        scaler,
        encoder_state,
        encoder_area,
    ) = prepare_data()

    # Étape 2: Entraînement du modèle
    print("\n2. Entraînement du modèle...")
    model = train_model(X_train_scaled, y_resampled, model_type="random_forest")

    # Étape 3: Évaluation du modèle
    print("\n3. Évaluation du modèle...")
    accuracy = evaluate_model(model, X_test_scaled, y_test)

    # Étape 4: Sauvegarde du modèle
    print("\n4. Sauvegarde du modèle...")
    save_model(model, scaler, encoder_state, encoder_area, "best_xgboost_model")

    print(f"\n=== PIPELINE TERMINÉ ===")
    print(f"Accuracy finale: {accuracy:.4f}")


if __name__ == "__main__":
    main()