# Prédiction du Prix Immobilier (Boston Housing)

Projet de Machine Learning (régression) avec interface web Flask, basé sur `krishnaik06/bostonhousepricing`.

## Structure du projet

- `boston.csv` : Jeu de données Boston Housing (506 observations, 13 variables + cible `MEDV`).
- `train.py` : Entraîne et compare `LinearRegression`, `Ridge` et `RandomForestRegressor`, puis sauvegarde `scaling.pkl` et `regmodel.pkl`.
- `app.py` : Application Flask exposant l'interface web (`/`) et l'API JSON (`/predict_api`).
- `templates/home.html` : Formulaire web en français.
- `Linear Regression ML Implementation.ipynb` : Notebook d'analyse exploratoire (EDA) et entraînement.

## Installation et lancement

### Windows (PowerShell)

```powershell
git clone https://github.com/Bahossi16/Pr-diction-du-Prix-Immobilier.git
cd Pr-diction-du-Prix-Immobilier
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train.py
python app.py
```

### Linux / macOS

```bash
git clone https://github.com/Bahossi16/Pr-diction-du-Prix-Immobilier.git
cd Pr-diction-du-Prix-Immobilier
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
python app.py
```

Ouvrir ensuite `http://127.0.0.1:5000` dans le navigateur.
