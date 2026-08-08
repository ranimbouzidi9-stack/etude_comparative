
# Étude comparative d'*entity resolution* — guide de lecture

## La question

Deux enseignes de grande distribution publient chacune leur catalogue en ligne,
avec leurs propres titres, leurs propres façons d'écrire une marque, leurs
propres rayons. Il faut décider, pour chaque couple d'offres, s'il s'agit du
**même produit du monde réel**.

C'est le problème classique de l'*entity resolution* (ou *record linkage*). La
littérature en distingue trois grandes familles de solutions ; les trois ont été
mises en œuvre ici, sur exactement le même jeu de données, avec exactement les
mêmes métriques.

| Notebook | Famille | Ce que c'est |
|---|---|---|
| `01` | guidée par la connaissance | **le pipeline construit pour la plateforme** |
| `02` | probabiliste | Fellegi & Sunter, 1969 — écrit de bout en bout pour cette étude |
| `03` | neuronale | plongements sémantiques multilingues — écrit pour cette étude |
| `04` | synthèse | les trois côte à côte, et la conclusion |

Les notebooks 02 et 03 sont des **méthodes alternatives essayées**, indépendantes
du pipeline de la plateforme : elles lisent la même entrée brute et ne partagent
aucun de ses champs ni de sa connaissance métier.

---

## La situation, en toute franchise

Le code de la plateforme est propriétaire et **n'accompagne pas cette étude**.
Cela a une conséquence qu'il faut connaître avant de lire les chiffres, et deux
mesures ont été prises pour la limiter.

**Ce qui est fourni à sa place.** Les *sorties* du pipeline sont livrées : pour
chacune des 772 paires candidates, le verdict, les six sous-scores et le motif
de chaque refus (`research/dataset/v1/pipeline01_predictions.csv`). Chaque
décision peut donc être ouverte et discutée ligne à ligne. Le notebook 01 montre
comment, avec une fonction `auditer()`.

**Une implémentation de référence.** La *méthode* — clé de blocage, score
composite, moteur de politiques, cascade de décision, construction des
référentiels — est réécrite dans `research/common/reference_impl.py`, sans
aucune dépendance à la plateforme, et donc entièrement rejouable. Le notebook 01
mesure son accord avec les décisions réelles du système :

- **100 %** sur le blocage (772 paires candidates sur 772, à l'identique) ;
- **85,6 %** sur les décisions.

L'écart de 14,4 % n'est pas du bruit : il correspond aux couches de politiques
écrites à la main, périmètre par périmètre, que l'implémentation de référence ne
reproduit pas volontairement. Le notebook chiffre leur apport — elles
convertissent 94 abstentions en décisions automatiques.

**Ce qui reste.** Les pipelines 02 et 03 sont intégralement rejouables ; le
pipeline 01 ne l'est qu'au niveau de sa méthode. Cette asymétrie est réduite,
pas supprimée. Elle figure en tête des limites du notebook 04.

---

## Étape 1 — Lire, sans rien installer

**Les quatre notebooks sont livrés déjà exécutés**, avec toutes leurs sorties,
tableaux et graphiques. VS Code, JupyterLab ou l'aperçu de GitHub les affichent
tels quels. Si l'objectif est de constater les résultats et de juger la méthode,
cette étape suffit.

Commencer par `research/notebooks/04_synthese.ipynb`.

---

## Étape 2 — Relancer les calculs

Cinq paquets suffisent. Ni base de données, ni Docker, ni PyTorch : les
plongements sémantiques du notebook 03 sont livrés pré-calculés, et l'algorithme
de Fellegi-Sunter est implémenté directement plutôt qu'importé d'une
bibliothèque.

```bash
python -m venv .venv

# Windows
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m ipykernel install --user --name etude-er --display-name "Étude ER"

# Linux / macOS
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name etude-er --display-name "Étude ER"
```

Puis, **depuis la racine de ce paquet** :

```bash
python verifier_installation.py
```

Ce contrôle prend une dizaine de secondes et vérifie notamment que
l'implémentation de référence retrouve exactement le blocage du système.

Ouvrir ensuite les notebooks en sélectionnant le noyau **Étude ER**. Chacun
s'exécute en moins de dix secondes.

> Le répertoire courant doit être la racine du paquet : les notebooks y
> cherchent le dossier `research/`.

Quelques cellules du notebook 01, signalées comme facultatives, appellent le code
de production pour vérifier le rejeu. Elles affichent `cellule sautée` ici, et
**aucune métrique n'en dépend** — leurs résultats sur la machine d'origine sont
conservés dans la version livrée exécutée.

---

## Dans quel ordre lire, et quoi regarder

**`research/dataset/v1/dataset_card.md`** — d'abord. La provenance des données,
la construction de la vérité terrain, et ses trois limites reconnues.

**`04_synthese.ipynb`** — le tableau comparatif, l'analyse de complémentarité
(qui trouve quoi que les autres ratent), et la conclusion. Section 4 pour le
verdict, section finale pour les limites.

**`01_pipeline_actuel_kg.ipynb`** — le pipeline de la plateforme, étape par
étape. Section 2 pour le blocage, section 3 pour la décision, **section 4 pour
la mesure d'accord avec l'implémentation de référence** — c'est là que se joue la
crédibilité de tout le notebook. Section 5 pour les performances.

**`02_pipeline_fellegi_sunter.ipynb`** — la méthode probabiliste. Section 4 pour
le tableau des poids appris sans étiquettes : le modèle y découvre seul que la
contenance est le champ le plus discriminant, et que le rayon ne vaut rien.

**`03_pipeline_neuronal.ipynb`** — la méthode neuronale. Section 2 pour sa cécité
aux contenances, section 4 pour la nature de ses erreurs.

---

## Les résultats

Régime **à froid** : aucun des trois pipelines ne reçoit d'étiquette. C'est le
régime de comparaison. 697 paires annotées à la main, quatre périmètres.

| | connaissance | Fellegi-Sunter | plongements |
|---|---:|---:|---:|
| paires candidates | 772 | 13 088 | 52 400 |
| *reduction ratio* | **0,9994** | 0,9898 | 0,9591 |
| *pairs completeness* | **0,9944** | 0,9665 | 0,9553 |
| précision | **0,919** | 0,450 | 0,805 |
| F1 | **0,790** | 0,409 | 0,506 |
| produits distincts fusionnés à tort | **5** | 28 | 16 |

Le pipeline de la plateforme domine sur tous les axes d'appariement. Il gagne en
particulier **les deux côtés d'un arbitrage** habituellement exclusif : le
meilleur *reduction ratio* et la meilleure *pairs completeness* à la fois.

Les trois méthodes restent complémentaires : leur union couvre 149 appariements
corrects, contre 124 pour la meilleure prise seule.

---

## Les limites, telles qu'elles figurent dans le notebook 04

**Asymétrie de vérifiabilité.** Voir plus haut : les pipelines 02 et 03 sont
entièrement rejouables, le 01 ne l'est qu'au niveau de sa méthode.

**Biais de sélection de la vérité terrain.** Une paire n'a été annotée que si le
blocage du pipeline 01 l'a un jour proposée. Le rappel des deux autres méthodes
est donc structurellement sous-estimé sur les paires qu'elles seules trouvent.

**Bruit d'annotation.** 58 paires ont été annotées plusieurs fois, 14 avec des
verdicts contradictoires — 24 % de désaccord sur les ré-annotations. Aucune
différence inférieure à ce plancher n'est interprétable.

**Le pipeline 01 joue à domicile.** Les quatre périmètres retenus ont chacun des
politiques écrites à la main sur ces données précises. Un périmètre non travaillé
lui serait défavorable, et l'étude ne le mesure pas.

**Deux enseignes seulement.** Tous les référentiels produits comptent donc
exactement deux offres : le regroupement de trois enregistrements ou plus autour
d'un même produit n'est pas évalué.

**Les deux méthodes concurrentes ont été écrites pour cette étude.** Un
spécialiste de chaque famille les réglerait sans doute mieux. Les précautions
prises sont documentées dans chaque notebook — balayage des seuils plutôt qu'une
valeur figée, et report du F1 au seuil oracle pour neutraliser ce choix.

---

## Contenu du paquet

```
research/
  dataset/v1/           jeu de données figé, sorties du pipeline 01,
                        plongements pré-calculés, fiche descriptive
  notebooks/            les quatre notebooks, déjà exécutés
  results/              résultats de chaque pipeline, en JSON
  common/               code de l'étude — chargement, métriques,
                        et les trois implémentations
requirements.txt
verifier_installation.py
```
