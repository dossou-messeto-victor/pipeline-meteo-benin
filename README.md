# Pipeline de prédiction météo pour le Bénin

**Auteur :** DOSSOU Mèsseto Victor, étudiant en Génie Mathématique et Modélisation (ENSGMM).

Correction statistique des prévisions d'un modèle physique (température et pluie) par apprentissage automatique, pour six villes du Bénin : Cotonou, Porto-Novo, Abomey, Parakou, Djougou et Natitingou. Le projet relie la simulation numérique (équations de l'atmosphère) et la data (apprentissage sur les erreurs passées).

## 📸 Aperçu du projet

### Vue d'ensemble et Prévisions
![Aperçu du dashboard](images/01-apercu-dashboard.png)
![Prévisions](images/02-prevision-temperatures.png)

### Performances du modèle
![Performance MAE](images/03-performance-mae.png)
![Matrice de confusion](images/04-matrice-confusion.png)

### Modélisation mathématique
![Courbe de fiabilité et Feature Importance](images/05-courbe-fiabilite.png)

### Analyse statistique avancée
![Observé vs prédit](images/08-observe-vs-predit.png)
![Matrice de corrélation](images/09-matrice-correlation.png)

### Données brutes
![Tableau de données](images/10-tableau-donnees.png)

---

## 🎯 Motivation
Ce projet me tient particulièrement à cœur. Il allie mes compétences en programmation à un enjeu local majeur : anticiper les aléas climatiques pour des secteurs vitaux comme l'agriculture au Bénin. Développé sous l'encadrement direct de mon docteur de simulation, c'est à travers ce projet que j'ai réellement saisi le sens profond de la modélisation numérique : transformer des équations mathématiques et des données brutes en un outil concret.

## Ce que fait le projet

1. **Ingestion** (`src/ingestion.py`) : prévisions passées et observations via [Open-Meteo](https://open-meteo.com) (couche _bronze_ dans `data/raw/`).
2. **Variables** (`src/features.py`) : calendrier, position, pluie et température des jours **précédents** uniquement (couche _gold_), avec vérification stricte de l'absence de fuite de données.
3. **Modèles** (`src/train.py`) : LightGBM pour la probabilité de pluie, la quantité de pluie et la température maximale.
4. **Évaluation** : découpage dans le temps avec pause de 7 jours, comparaison à la climatologie et à la prévision brute, calcul des gains (Skill Scores).
5. **Tableau de bord** (`dashboard/app.py`) : Streamlit + Plotly, avec design premium (CSS personnalisé) et 5 onglets d'analyse (Prévision, Performance, Modélisation, Validation Statistique, Données).

## Démarrage rapide

```bash
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt

python -m src.pipeline demo          # données FICTIVES, aucune connexion requise
python -m streamlit run dashboard/app.py
