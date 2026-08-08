c# Étude comparative d'*entity resolution*

Une seule question : **quelle méthode reconnaît le mieux que deux
enregistrements décrivent le même produit ?**

Le pipeline en production est étudié comme un cas ; deux autres méthodes ont été
essayées sur la même donnée, indépendamment de lui. L'objet de l'étude est de
justifier le choix retenu.

| Notebook | Famille | État |
|---|---|---|
| `01_pipeline_actuel_kg.ipynb` | règles + graphe de connaissance (le système en production) | ✅ |
| `02_pipeline_fellegi_sunter.ipynb` | record linkage probabiliste (Fellegi & Sunter, 1969) | ✅ |
| `03_pipeline_neuronal.ipynb` | plongements sémantiques + voisinage approché | ✅ |
| `04_synthese.ipynb` | comparaison des trois et verdict | ✅ |

## Résultats, en un coup d'œil

Régime à froid, 697 paires annotées, quatre périmètres.

| | connaissance | Fellegi-Sunter | plongements |
|---|---:|---:|---:|
| paires candidates | 772 | 13 088 | 52 400 |
| reduction ratio | **0,9994** | 0,9898 | 0,9591 |
| pairs completeness | **0,9944** | 0,9665 | 0,9553 |
| précision | **0,919** | 0,450 | 0,805 |
| F1 automatique | **0,790** | 0,409 | 0,506 |
| F1 décisif | **0,932** | 0,585 | 0,830 |
| fusions à tort | **5** | 28 | 16 |
| gain d'annotation | +0,000 | **+0,284** | +0,064 |
| stabilité entre deux runs | 0,719 | 0,631 | **0,906** |
| décisions humaines conservées | **41 %** | aucune mémoire | aucune mémoire |

**Sur l'appariement, le pipeline en production domine sur tous les axes** :
précision, F1, rappel de blocking pour le coût le plus faible, et le moins de
produits distincts fusionnés à tort. Il trouve à lui seul 50 appariements
corrects que ni l'un ni l'autre ne trouve.

Un seul axe lui échappe, secondaire par rapport à la question posée : les
annotations ne le font pas progresser, là où un modèle probabiliste réestime ses
paramètres.

## Contrainte de diffusion

**Le code de la plateforme ne peut pas être partagé.** Toute l'étude est
construite autour de cette contrainte, sans y perdre en rigueur :

- les **sorties** du pipeline en production sont gelées dans le dataset
  (décisions, six sous-scores, motifs de chaque refus) — ce sont des données ;
- la **méthode** est réécrite dans `common/reference_impl.py`, sans aucune
  dépendance à `src/` ni `scripts/`, et son accord avec les sorties gelées est
  mesuré dans le notebook : **100 % sur le blocking, 85,6 % sur les décisions**.

L'écart de 14,4 % correspond aux sept couches de politiques écrites à la main
périmètre par périmètre, volontairement non reproduites. Le notebook le chiffre :
elles convertissent 94 abstentions en décisions automatiques. C'est un résultat
de l'étude, pas une approximation.

## Arborescence

```
research/
  dataset/
    build_dataset.py             gèle le dataset depuis PostgreSQL      [ne sort pas]
    build_pipeline01_outputs.py  gèle les sorties du pipeline           [ne sort pas]
    build_embeddings.py          encode les titres (PyTorch)            [ne sort pas]
    v1/
      offers.csv                 entrée brute — la SEULE entrée autorisée
      gold_pairs.csv             vérité terrain (697 paires annotées)
      categories.csv             arbre canonique
      kg/                        connaissance métier du pipeline 1
      pipeline01_specs.jsonl     champs normalisés (sortie étape 1)
      pipeline01_predictions.csv décisions gelées, 3 régimes, 2 316 lignes
      pipeline01_predictions_run2.csv  décisions au scraping suivant simulé
      embeddings.npy             plongements du pipeline 3 (384 dimensions)
      embeddings_run2.npy        les mêmes, au scraping suivant
      reference_specs.jsonl      normalisation en base — contrôle       [ne sort pas]
      reference_clusters.csv     référentiels actuels — sortie, pas vérité
      manifest.json              comptages + empreintes SHA-256
      dataset_card.md            fiche descriptive et limites
  common/
    dataset.py                   chargement du dataset et des sorties gelées
    evaluation.py                métriques partagées par les 3 pipelines
    reference_impl.py            implémentation de référence du pipeline 1
    pipeline_fs.py               pipeline 2, Fellegi-Sunter de bout en bout
    pipeline_neural.py           pipeline 3, sur vecteurs pré-calculés
    persistence.py               empreintes d'offres, simulation de re-scraping
    pipeline_kg.py               rejeu du code de production             [ne sort pas]
  notebooks/
    _build_0*.py                 génèrent les notebooks                 [ne sortent pas]
  results/                       sorties JSON de chaque pipeline
  package_standalone.py          fabrique le paquet à envoyer
  verify_scorer_refactor.py      non-régression du scorer               [ne sort pas]
```

Les fichiers marqués `[ne sort pas]` importent la plateforme ou révèlent son
schéma. `package_standalone.py` les exclut et **refuse de produire un paquet**
s'il détecte un `import src.` ou `import scripts.` dans un `.py` embarqué.

## Environnement

```bash
python -m venv .venv-research
.venv-research/Scripts/python.exe -m pip install pandas numpy sqlalchemy \
    psycopg2-binary pyarrow rapidfuzz networkx matplotlib ipykernel nbformat \
    nbclient python-dotenv
.venv-research/Scripts/python.exe -m ipykernel install --user \
    --name pfe-research --display-name "Python (research)"
```

Le noyau `Python (research)` est celui à sélectionner dans VS Code.

## Régénérer

```bash
# 1. dataset brut (nécessite PostgreSQL sur localhost:5432)
.venv-research/Scripts/python.exe research/dataset/build_dataset.py

# 2. sorties gelées du pipeline (nécessite src/ et scripts/)
.venv-research/Scripts/python.exe research/dataset/build_pipeline01_outputs.py

# 3. plongements (environnement séparé : PyTorch ne s'installe pas dans
#    l'arborescence du projet, limite de longueur de chemin Windows)
C:/Users/dell/erv/Scripts/python.exe research/dataset/build_embeddings.py

# 4. notebooks (dans l'ordre : la synthèse lit les résultats des trois autres)
for n in 01 02 03 04; do
  .venv-research/Scripts/python.exe research/notebooks/_build_$n.py
done

# 5. paquet à envoyer
.venv-research/Scripts/python.exe research/package_standalone.py --zip
```

Les notebooks sont générés par script pour que le texte narratif reste lisible
en revue de code. Éditer `_build_01.py`, pas le `.ipynb`.

## Paquet autonome (envoi à l'encadrant)

`dist/etude-entity-resolution.zip` — 0,8 Mo compressé, 30 fichiers, **zéro ligne
de code de la plateforme**. Validé en isolation : extrait ailleurs, sans
PostgreSQL et sans `src/`, le notebook 1 s'exécute en 4 secondes sans erreur ;
la seule cellule qui appelait le code de production affiche `cellule sautée`.

## Règles de l'étude

Trois règles rendent la comparaison défendable. Les enfreindre invalide les
chiffres.

1. **Une seule entrée.** Les trois pipelines lisent `offers.csv` et rien
   d'autre. La connaissance métier `kg/` est un actif du pipeline 1 ; les
   pipelines 2 et 3 ne la lisent pas.

2. **Pas de fuite de labels.** `gold_pairs.csv` vient de la mémoire de paires,
   qui est aussi un composant du pipeline 1. Le régime de comparaison est le
   régime **à froid** : aucun label fourni à aucun pipeline. Les régimes avec
   labels sont mesurés séparément et étiquetés comme tels.

3. **Un seul découpage.** `evaluation.split_gold(ds, test_ratio=0.4, seed=42)`
   pour tous. Le régime « généralisation » n'a de sens que si les trois
   pipelines apprennent sur les mêmes paires et sont testés sur les mêmes.

## Limites connues, à citer dans le mémoire

- **Asymétrie de vérifiabilité.** Les pipelines 2 et 3 seront entièrement
  rejouables ; le pipeline 1 ne l'est qu'au niveau de sa méthode. L'atténuation
  est réelle — sorties auditables paire par paire, accord de 85,6 % avec
  l'implémentation de référence, empreintes SHA-256 — mais elle ne supprime pas
  la différence. À énoncer, pas à contourner.
- **Biais de sélection.** Une paire n'a été annotée que si le blocking du
  pipeline actuel l'a un jour proposée. Les paires que seuls les pipelines 2 ou
  3 trouvent n'ont pas de label : elles alimentent la boucle d'annotation du
  système au lieu d'être comptées fausses.
- **Bruit d'annotation.** 58 paires ont été annotées plusieurs fois, 14 avec des
  verdicts contradictoires. C'est le plancher de bruit de toute mesure ici.
- **Monde clos.** Le dataset couvre 4 périmètres. Le rattrapage inter-rayons du
  pipeline 1 atteint en production des rayons absents du dataset (13 paires) :
  hors mesure pour les trois pipelines, à égalité.
- **Sur-apprentissage.** Les quatre périmètres retenus ont chacun du code de
  politique dédié dans le système, écrit sur ces données. Le pipeline 1 joue à
  domicile ; c'est à dire explicitement.
- **Deux enseignes seulement.** Tous les référentiels produits comptent donc
  exactement deux offres : le regroupement de trois enregistrements ou plus n'est
  pas évalué. La transitivité crée un risque de fusion en chaîne absent avec deux
  sources — le pipeline 1 le traite déjà par une contrainte d'au plus une offre
  par enseigne, mais ce garde-fou n'est pas testé au-delà de deux sources.
