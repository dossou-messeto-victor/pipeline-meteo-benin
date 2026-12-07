### Principe
Le modèle ne prédit pas la météo à partir de rien : il **corrige** la prévision d'un modèle physique (équations de l'atmosphère) en apprenant ses erreurs habituelles pour chaque ville.

### Données
- **Entrées** : prévisions passées du modèle physique (température, pluie, humidité, pression, vent), calendrier, observations des jours précédents, position de la ville.
- **Vérité terrain** : réanalyse ERA5 via Open-Meteo. Pour la pluie, CHIRPS ou IMERG (satellites) ou des stations seraient préférables ; voir la section Limites du README.

### Modèles (LightGBM)
1. Probabilité de pluie (≥ 1 mm) : classification.
2. Quantité de pluie les jours pluvieux : régression ; la sortie est une espérance (probabilité × quantité).
3. Température maximale : correction du biais de la prévision brute.

### Évaluation
- Découpage dans le temps (80 % passé / 20 % futur) avec une pause de 7 jours entre les deux.
- Références : climatologie (moyenne par ville et par mois) et prévision brute.
- Scores : Brier (pluie oui/non), erreur moyenne absolue (pluie, température) et gain relatif face à chaque référence.

### Limites
Le modèle reconnaît des régularités, il ne comprend pas la physique. Il ne peut pas deviner un orage que le modèle physique n'a pas vu. La pluie reste la variable la plus difficile à prévoir.
