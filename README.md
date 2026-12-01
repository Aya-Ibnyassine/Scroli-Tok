# ScroliTok

**Scrolli 3la goustek**

Application intelligente de recommandation personnalisée de vidéos courtes inspirée de TikTok.

## Contexte académique

- Établissement : ENSA de Fès
- Filière : ISDIA – 5ème année
- Module : Systèmes de recommandation
- Encadrante : Pr. Hanae Moussaoui

## Objectifs

- Développer et comparer plusieurs systèmes de recommandation.
- Personnaliser les recommandations selon les interactions utilisateurs.
- Développer une application web fonctionnelle.
- Intégrer un moteur de recommandation dynamique.

## Dataset

KuaiRec Big Matrix exclusivement.

- 7 176 utilisateurs
- 10 728 vidéos
- 12 530 806 interactions
- Feedback implicite

Documentation : https://kuairec.com/

Le catalogue vidéo de démonstration est distinct des vidéos historiques de KuaiRec. Aucune correspondance arbitraire entre leurs identifiants n'est autorisée.

## Modèles de recommandation

- Popularity-Based Baseline
- User-Based Collaborative Filtering
- Item-Based Collaborative Filtering
- Matrix Factorization
- Content-Based Filtering
- Hybrid Recommendation

## Technologies

Python 3.11, Pandas, NumPy, SciPy, Scikit-learn, FastAPI, Uvicorn, SQLAlchemy, SQLite, HTML, CSS et JavaScript.

## Collaboration

Le projet utilise un repository GitHub privé et une seule branche main.

Chaque membre modifie uniquement les fichiers relevant de sa responsabilité.

Les datasets, vidéos, modèles entraînés, matrices, bases SQLite et secrets ne doivent pas être envoyés sur GitHub.

## Installation

```powershell
git clone https://github.com/abderrahmane8006/Scroli-Tok.git ScroliTok
cd ScroliTok
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Documentation

- docs/CONTRACT.md : interfaces et conventions communes.
- docs/contributions.md : répartition des responsabilités.

## Statut

Projet en cours de développement.