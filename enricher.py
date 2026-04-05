"""
enricher.py - Enrichissement des predictions par LLM (Claude)

CE QUE CE FICHIER FAIT :
Prend une prediction XGBoost (ex: "Arsenal 62% de chances") et la
soumet a Claude avec du contexte non-quantifiable (blessures, meteo,
motivation) pour obtenir un ajustement raisonne.

POURQUOI C'EST PUISSANT :
XGBoost ne voit que des chiffres. Il ne sait pas que :
- Le gardien titulaire est blesse (annonce 2h avant le match)
- Il pleut des cordes (favorise les equipes defensives)
- L'equipe joue la Ligue des Champions dans 3 jours (rotation)
- Le derby local motive les joueurs differemment

Claude peut raisonner sur tout ca et ajuster la probabilite de +/- X%.

ARCHITECTURE "DEUX CERVEAUX" :
1. Cerveau rapide (XGBoost) : probabilite brute basee sur les stats
2. Cerveau lent (Claude) : raisonnement contextuel qui ajuste

C'est exactement l'architecture QuantIntelli et le pattern recommande
par la litterature academique (LLM-as-a-Prophet, 2025).

PREREQUIS :
- Cle API Anthropic dans le fichier .env
- pip install anthropic python-dotenv
"""

import os
import json
from dotenv import load_dotenv

# Charger la cle API depuis .env
load_dotenv()

# On essaie d'importer anthropic, mais si pas installe on continue
# (pour que le code soit lisible meme sans la cle API)
try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False


def create_enrichment_prompt(match_data):
    """
    Construit le prompt structure pour Claude.

    CONCEPT : PROMPT ENGINEERING
    La qualite de la reponse de Claude depend enormement du prompt.
    Les bonnes pratiques :
    1. Donner un ROLE clair ("tu es un analyste sportif")
    2. Fournir des DONNEES structurees (pas du texte vague)
    3. Demander un FORMAT precis (JSON, pas de blabla)
    4. Donner des CONTRAINTES (ajustement max +/- 15%)

    On utilise un prompt en 3 parties :
    - System : le role et les regles
    - User : les donnees du match specifique
    """

    system_prompt = """Tu es un analyste sportif expert. 
On te donne une prediction statistique (XGBoost) pour un match et des informations contextuelles.

Ton role : ajuster la probabilite en tenant compte des facteurs que le modele statistique ne peut pas capturer.

REGLES STRICTES :
1. L'ajustement maximum est de +/- 15 points de pourcentage
2. Tu dois JUSTIFIER chaque ajustement avec un facteur precis
3. Si tu n'as pas de raison de changer, garde la prediction originale
4. Reponds UNIQUEMENT en JSON valide, pas de texte autour

FORMAT DE REPONSE :
{
    "adjusted_home_prob": 0.XX,
    "adjusted_draw_prob": 0.XX, 
    "adjusted_away_prob": 0.XX,
    "adjustment_reasons": ["raison 1", "raison 2"],
    "confidence": "high/medium/low",
    "key_factors": ["facteur 1", "facteur 2"]
}"""

    user_prompt = f"""MATCH : {match_data['home_team']} vs {match_data['away_team']}
COMPETITION : {match_data.get('league', 'Unknown')}
DATE : {match_data.get('date', 'Unknown')}

PREDICTION XGBOOST (modele statistique) :
- Victoire domicile : {match_data['xgb_home_prob']:.1%}
- Match nul : {match_data['xgb_draw_prob']:.1%}
- Victoire exterieur : {match_data['xgb_away_prob']:.1%}

COTES BOOKMAKER :
- Domicile : {match_data.get('home_odds', 'N/A')}
- Nul : {match_data.get('draw_odds', 'N/A')}
- Exterieur : {match_data.get('away_odds', 'N/A')}

CONTEXTE (informations non-quantifiables) :
{match_data.get('context', 'Aucune information contextuelle disponible.')}

ELO RATINGS :
- {match_data['home_team']} : {match_data.get('home_elo', 'N/A')}
- {match_data['away_team']} : {match_data.get('away_elo', 'N/A')}

Analyse le contexte et ajuste les probabilites si necessaire.
Reponds uniquement en JSON."""

    return system_prompt, user_prompt


def call_claude(system_prompt, user_prompt, api_key=None):
    """
    Appelle l'API Claude pour obtenir l'enrichissement.

    CONCEPT : API (Application Programming Interface)
    Une API c'est une porte d'entree pour communiquer avec un service.
    On envoie une requete (notre prompt) et on recoit une reponse (l'analyse).

    anthropic.Anthropic() cree un client qui sait parler a l'API Claude.
    client.messages.create() envoie le prompt et recoit la reponse.

    max_tokens : nombre max de "mots" dans la reponse (500 suffit pour du JSON)
    temperature : 0 = deterministe (meme input = meme output), 1 = creatif
    Pour de l'analyse, on veut temperature basse (0.2) = coherent et factuel.
    """
    if not ANTHROPIC_AVAILABLE:
        print("   Module 'anthropic' non installe.")
        print("   Installe-le avec : pip install anthropic")
        return None

    key = api_key or os.getenv("ANTHROPIC_API_KEY")
    if not key:
        print("   Cle API Anthropic manquante dans .env")
        return None

    client = anthropic.Anthropic(api_key=key)

    try:
        message = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=500,
            temperature=0.2,
            system=system_prompt,
            messages=[
                {"role": "user", "content": user_prompt}
            ],
        )

        # Extraire le texte de la reponse
        response_text = message.content[0].text

        # Parser le JSON
        result = json.loads(response_text)
        return result

    except json.JSONDecodeError:
        print(f"   Erreur : reponse non-JSON de Claude")
        print(f"   Reponse brute : {response_text[:200]}")
        return None
    except Exception as e:
        print(f"   Erreur API : {e}")
        return None


def enrich_prediction(match_data, api_key=None):
    """
    Pipeline complet : construit le prompt, appelle Claude, retourne le resultat.

    C'est la fonction principale que les autres modules appellent.

    Params :
        match_data : dict avec les infos du match (voir create_enrichment_prompt)
        api_key : cle API Anthropic (optionnel si dans .env)

    Retourne :
        dict avec les probabilites ajustees et les raisons
    """
    print(f"   Enrichissement : {match_data['home_team']} vs {match_data['away_team']}")

    system_prompt, user_prompt = create_enrichment_prompt(match_data)
    result = call_claude(system_prompt, user_prompt, api_key)

    if result:
        # Calculer l'ajustement par rapport a XGBoost
        home_adj = result["adjusted_home_prob"] - match_data["xgb_home_prob"]
        print(f"   XGBoost: {match_data['xgb_home_prob']:.1%} -> "
              f"Enrichi: {result['adjusted_home_prob']:.1%} "
              f"(ajustement: {home_adj:+.1%})")
        for reason in result.get("adjustment_reasons", []):
            print(f"   > {reason}")
    else:
        print("   Enrichissement indisponible, on garde la prediction XGBoost")
        result = {
            "adjusted_home_prob": match_data["xgb_home_prob"],
            "adjusted_draw_prob": match_data["xgb_draw_prob"],
            "adjusted_away_prob": match_data["xgb_away_prob"],
            "adjustment_reasons": ["Pas d'enrichissement LLM disponible"],
            "confidence": "low",
            "key_factors": [],
        }

    return result


def demo_without_api():
    """
    Demonstration du pipeline SANS appeler l'API.

    Utile pour comprendre le flux sans avoir de cle API.
    Simule ce que Claude repondrait.
    """
    print("=" * 60)
    print("DEMO : Enrichissement LLM (simulation sans API)")
    print("=" * 60)

    # Scenario de demo
    match = {
        "home_team": "Liverpool",
        "away_team": "Chelsea",
        "league": "Premier League",
        "date": "2026-04-10",
        "xgb_home_prob": 0.62,
        "xgb_draw_prob": 0.20,
        "xgb_away_prob": 0.18,
        "home_odds": 1.85,
        "draw_odds": 3.60,
        "away_odds": 4.50,
        "home_elo": 1650,
        "away_elo": 1580,
        "context": (
            "- Le gardien titulaire de Chelsea est blesse (annonce ce matin)\n"
            "- Liverpool joue la Ligue des Champions mardi prochain\n"
            "- Derby : ambiance electrique a Anfield\n"
            "- Pluie prevue (terrain lourd favorise les equipes physiques)\n"
            "- Chelsea n'a pas gagne a Anfield depuis 2021"
        ),
    }

    print(f"\n   MATCH : {match['home_team']} vs {match['away_team']}")
    print(f"   Ligue : {match['league']}")
    print()
    print(f"   PREDICTION XGBOOST :")
    print(f"   Home: {match['xgb_home_prob']:.0%}  "
          f"Draw: {match['xgb_draw_prob']:.0%}  "
          f"Away: {match['xgb_away_prob']:.0%}")
    print()
    print(f"   CONTEXTE :")
    for line in match['context'].split('\n'):
        print(f"   {line}")

    # Simulation de la reponse de Claude
    print()
    print("   ENRICHISSEMENT CLAUDE (simule) :")
    print("   --------------------------------")

    simulated_response = {
        "adjusted_home_prob": 0.67,
        "adjusted_draw_prob": 0.19,
        "adjusted_away_prob": 0.14,
        "adjustment_reasons": [
            "Gardien titulaire de Chelsea absent -> +3% pour Liverpool",
            "Liverpool joue la LDC mardi -> -2% (risque de rotation)",
            "Historique Anfield depuis 2021 -> +2% pour Liverpool",
            "Terrain lourd favorise Liverpool (plus physique) -> +2%",
        ],
        "confidence": "medium",
        "key_factors": [
            "Blessure gardien Chelsea (impact majeur)",
            "Calendrier charge Liverpool (impact modere)",
        ],
    }

    home_adj = simulated_response["adjusted_home_prob"] - match["xgb_home_prob"]
    print(f"   XGBoost: {match['xgb_home_prob']:.0%} -> "
          f"Enrichi: {simulated_response['adjusted_home_prob']:.0%} "
          f"(ajustement: {home_adj:+.0%})")
    print()
    for reason in simulated_response["adjustment_reasons"]:
        print(f"   > {reason}")
    print()
    print(f"   Confiance : {simulated_response['confidence']}")
    print(f"   Facteurs cles : {', '.join(simulated_response['key_factors'])}")

    # Comparaison avec les cotes du bookmaker
    print()
    print("   COMPARAISON AVEC LE BOOKMAKER :")
    implied_home = 1 / match["home_odds"]
    edge_xgb = match["xgb_home_prob"] - implied_home
    edge_enriched = simulated_response["adjusted_home_prob"] - implied_home
    print(f"   Bookmaker implied : {implied_home:.0%}")
    print(f"   Edge XGBoost seul : {edge_xgb:+.1%}")
    print(f"   Edge apres Claude : {edge_enriched:+.1%}")
    print(f"   -> Claude augmente l'edge de {edge_enriched - edge_xgb:+.1%}")

    return simulated_response


if __name__ == "__main__":
    demo_without_api()
