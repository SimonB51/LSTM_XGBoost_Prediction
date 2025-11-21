Prédiction de séries temporelles financières (Actions, Forex, Crypto)
Modèles ARIMA, LSTM & XGBoost — Étude comparative

Objectif du projet
Explorer et comparer les performances sur plusieurs actifs (actions, forex, crypto) de différentes approches de modélisation :

Modèles classiques (ARIMA)

Réseaux de neurones séquentiels (LSTM)

Boosting d'arbres de décision (XGBoost)

Le tout sur prévision de prix minute, comme le font les hedge funds et desks quantitatifs.

Contexte et motivation
Actions US (ex : Microsoft 
, Tesla 
) : marchés très liquides, tendance "efficient market", difficile de battre la persistance sur horizons très courts.

Crypto/Forex : marchés potentiellement moins efficients, plus volatils, meilleures opportunités de détection de patterns complexes.

L'objectif : déterminer dans quels cas les méthodes ML avancées (LSTM, XGBoost) arrivent à dépasser la baseline naïve ou un ARIMA classique.

Modèles utilisés
1. ARIMA (AutoRegressive Integrated Moving Average)
Modèle linéaire qui anticipe le prochain prix comme une combinaison (auto-régression) de prix et d'erreurs passées. Classique en finance pour capter tendance, saisonnalité, patterns réguliers.

2. LSTM (Long Short-Term Memory)
Réseau de neurones récurrent pour apprendre les dépendances à long terme dans la série des prix, capable (en théorie) de repérer des patterns non linéaires ou irrégularités du marché.

3. XGBoost sur résidu ARIMA
ARIMA prédit la structure linéaire, XGBoost apprend à modéliser ce qui reste (non-linéarité, signaux exogènes, etc.). Technique utilisée dans certaines équipes quantitatives et en recherche institutionnelle.

| Modèle                 | MSE    | MAE    |
| ---------------------- | ------ | ------ |
| Baseline (persistance) | 0.0735 | 0.1990 |
| ARIMA + LSTM           | 0.0750 | 0.2005 |
| ARIMA + XGBoost        | 0.0894 | 0.2255 |

Constat :

La baseline (persistance) reste difficile à battre à la minute : le marché actions US est quasi-efficient à ce pas de temps.

LSTM : légère sur-spécialisation, ne gagne pas sur la baseline naïve.

XGBoost+ARIMA : performances inférieures à la baseline — sur horizons très courts, la random walk prédomine.
