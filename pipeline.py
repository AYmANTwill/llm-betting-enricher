"""
pipeline.py - Pipeline complet : XGBoost -> Claude -> Decision

Ce script montre le flux de bout en bout :
1. On recoit les donnees d'un match
2. XGBoost genere une prediction de base
3. On collecte le contexte (news, meteo, blessures)
4. Claude analyse le contexte et ajuste la prediction
5. On compare avec les cotes du bookmaker
6. On decide si on parie et combien (Kelly)

C'est le "two-brain agent" du blueprint :
- Cerveau 1 (XGBoost) = rapide, quantitatif, systematique
- Cerveau 2 (Claude) = lent, qualitatif, raisonne

Usage :
    python pipeline.py
"""

from enricher import demo_without_api


def kelly_fraction(prob, odds):
    """Calcule la fraction Kelly pour un pari."""
    kelly = (prob * odds - 1) / (odds - 1)
    if kelly <= 0:
        return 0.0
    return kelly * 0.25  # Fractional Kelly a 25%


def run_pipeline():
    """
    Execute le pipeline complet sur un scenario de demo.

    En production, ce pipeline serait connecte a :
    - Le modele XGBoost entraine (Repo 3)
    - The Odds API pour les cotes live (Repo 1)
    - L'API Claude pour l'enrichissement
    - Le Kelly criterion pour le sizing (Repo 4)
    - Le portfolio optimizer (Repo 5)
    """
    print("=" * 60)
    print("PIPELINE COMPLET : XGBoost -> Claude -> Decision")
    print("=" * 60)

    # Etape 1 : Prediction XGBoost (simulee ici)
    print("\n[ETAPE 1] Prediction XGBoost")
    print("   Home: 62%  Draw: 20%  Away: 18%")

    # Etape 2 : Enrichissement Claude
    print("\n[ETAPE 2] Enrichissement contextuel Claude")
    result = demo_without_api()

    # Etape 3 : Decision de pari
    print("\n" + "=" * 60)
    print("[ETAPE 3] DECISION DE PARI")
    print("=" * 60)

    # Donnees du match
    home_odds = 1.85
    implied = 1 / home_odds

    # Comparer les deux approches
    approaches = [
        ("XGBoost seul", 0.62),
        ("XGBoost + Claude", result["adjusted_home_prob"]),
    ]

    bankroll = 1000

    print(f"\n   Cote bookmaker : {home_odds} (implied: {implied:.1%})")
    print(f"   Bankroll : {bankroll}")
    print()

    for name, prob in approaches:
        edge = prob - implied
        kelly = kelly_fraction(prob, home_odds)
        mise = bankroll * kelly
        ev = prob * home_odds - 1

        if kelly > 0:
            print(f"   {name}:")
            print(f"     Probabilite : {prob:.1%}")
            print(f"     Edge vs bookmaker : {edge:+.1%}")
            print(f"     Expected Value : {ev:+.1%}")
            print(f"     Kelly 25% : {kelly:.1%} du bankroll")
            print(f"     Mise recommandee : {mise:.1f} euros")
            print()

    print("   CONCLUSION :")
    print("   L'enrichissement Claude augmente l'edge et donc la mise.")
    print("   Le contexte (blessure gardien, historique Anfield) apporte")
    print("   de l'information que XGBoost ne peut pas capturer seul.")

    print("\n" + "=" * 60)
    print("Pipeline termine !")
    print("=" * 60)


if __name__ == "__main__":
    run_pipeline()
