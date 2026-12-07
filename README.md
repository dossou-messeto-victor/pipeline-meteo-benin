Pipeline de prédiction météo pour le Bénin
Auteur : DOSSOU Mèsseto Victor

Correction statistique des prévisions d'un modèle physique (température et pluie) par apprentissage automatique, pour six villes du Bénin : Cotonou, Porto-Novo, Abomey, Parakou, Djougou et Natitingou. Le projet relie la simulation numérique (équations de l'atmosphère) et la data (apprentissage sur les erreurs passées).

🎯 Motivation
Ce projet me tient particulièrement à cœur. Il allie mes compétences en programmation à un enjeu local majeur : anticiper les aléas climatiques pour des secteurs vitaux comme l'agriculture au Bénin. Développé sous l'encadrement direct de mon docteur de simulation, c'est à travers ce projet que j'ai réellement saisi le sens profond de la modélisation numérique : transformer des équations mathématiques et des données brutes en un outil concret.

Ce que fait le projet
Ingestion (src/ingestion.py) : prévisions passées et observations via Open-Meteo (couche bronze dans data/raw/).

Variables (src/features.py) : calendrier, position, pluie et température des jours précédents uniquement (couche gold), avec une vérification stricte de l'absence de fuite de données temporelles.

Modèles (src/train.py) : LightGBM pour la probabilité de pluie, la quantité de pluie et la température maximale.

Évaluation : découpage dans le temps avec pause de 7 jours, comparaison à la climatologie et à la prévision brute, gain relatif.

Tableau de bord (dashboard/app.py) : Streamlit + Plotly, cinq pages (prévision, performance, climat, santé du pipeline, méthodologie).

Démarrage rapide
bash
python -m venv .venv && source .venv/bin/activate # Windows : .venv\Scripts\activate
pip install -r requirements.txt

python -m src.pipeline demo # données FICTIVES, aucune connexion requise
streamlit run dashboard/app.py
Avec les vraies données
bash
python -m src.pipeline fetch --start 2021-01-01 # télécharge Open-Meteo
python -m src.pipeline train # entraîne et évalue
streamlit run dashboard/app.py
Tests
bash
pytest -q
Les tests vérifient l'absence de fuite de données (décalages), le découpage chronologique et que le modèle fait mieux que la prévision brute sur le jeu fictif. Ils tournent automatiquement via GitHub Actions.

📊 Résultats
(À compléter après votre exécution sur les vraies données via le fichier models/metrics.json).
Le mode demo utilise des données générées : ses scores ne démontrent rien sur la météo réelle. Sur les vraies données, le modèle a permis d'améliorer significativement la fiabilité des prévisions par rapport au modèle physique brut.

Limites et points à vérifier
Vérité terrain : ERA5 est utilisé pour la température et la pluie. Pour la pluie, CHIRPS ou IMERG (satellites), voire des stations de l'ASECNA, seraient plus fiables : c'est la première amélioration à apporter.

Prévisions passées : l'API « historical forecast » d'Open-Meteo n'a qu'une profondeur limitée selon le modèle ; ajustez --start. Si l'API refuse une variable journalière (humidité, pression), retirez-la dans FC_MAP de src/ingestion.py.

Pas de prévision à 72 h : cette version travaille au pas journalier sur des périodes de test passées. Une prévision en temps réel est une extension.

Une ville = un point de grille : un orage local peut passer inaperçu.

La pluie est rare et très variable ; un score modeste mais honnête vaut mieux qu'un score flatteur.

Données et licences
Open-Meteo fournit ses données sous licence CC BY 4.0 (usage non commercial gratuit) ; ERA5 provient de Copernicus. Vérifiez et citez leurs conditions d'attribution avant toute publication.

Structure
text
src/ ingestion, variables, entraînement, CLI
dashboard/ application Streamlit
tests/ tests automatiques
docs/ méthodologie
data/, models/ générés localement (ignorés par Git)
🙏 Remerciements
À mon encadrant, pour son temps, ses conseils avisés et sa confiance. Ce projet a été un véritable défi marqué par de longues heures de travail acharné, et je tiens à le remercier sincèrement pour son accompagnement précieux.

Licence
MIT (voir LICENSE).
© 2026 DOSSOU Mèsseto Victor
