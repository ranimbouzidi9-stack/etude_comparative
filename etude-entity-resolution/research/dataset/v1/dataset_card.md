# Fiche dataset — étude comparative *entity resolution*

**Version** `v1` · généré le 2026-08-08 · 2 enseignes tunisiennes
(Carrefour = site 4, Géant Tunis City = site 6).

## À quoi sert ce dataset

Trois pipelines d'*entity resolution* doivent apparier les offres des deux
enseignes. Pour que la comparaison soit valide, ils partent **exactement** de la
même entrée : `offers.csv`, qui ne contient que ce que le scraping a récolté.
Aucune sortie du pipeline actuel n'est fournie en entrée.

## Périmètres retenus

| Périmètre canonique | offres | Carrefour | Géant | produit cartésien | paires annotées |
|---|---:|---:|---:|---:|---:|
| `alimentaire.epicerie_salee.huiles` | 204 | 114 | 90 | 10 260 | 95 |
| `alimentaire.epicerie_salee.conserves_poisson` | 248 | 133 | 115 | 15 295 | 188 |
| `alimentaire.epicerie_salee.sauces_assaisonnements` | 951 | 405 | 546 | 221 130 | 125 |
| `hygiene_beaute.dentaire` | 597 | 329 | 268 | 88 172 | 290 |

264 offres supplémentaires sont rangées par leur site sur un
nœud **parent** (`alimentaire.epicerie_salee`, `hygiene_beaute`). Le pipeline actuel les
autorise comme contexte d'appariement ; elles sont donc incluses, marquées
`role=context`, et offertes aux trois pipelines à égalité.

## Fichiers

| Fichier | Rôle | Qui le lit |
|---|---|---|
| `offers.csv` | entrée brute (2264 offres) | **les 3 pipelines** |
| `offers_raw.jsonl` | payload `offre_brute` complet | les 3 pipelines |
| `categories.csv` | arbre canonique (63 nœuds) | les 3 pipelines |
| `gold_pairs.csv` | vérité terrain humaine (697 paires) | évaluation |
| `kg/*.json` | connaissance métier du système | pipeline 1 seul |
| `pipeline01_specs.jsonl` | champs normalisés, sortie de l'étape 1 | pipeline 1 |
| `pipeline01_predictions.csv` | décisions gelées du système, 3 régimes | **chiffres officiels** |
| `reference_clusters.csv` | référentiels actuels (184) | comparaison de sortie |
| `reference_specs.jsonl` | normalisation lue en base — contrôle interne | ne quitte pas la plateforme |

### Les sorties gelées du pipeline 1

Le code du système est propriétaire et n'accompagne pas cette étude. Ses
**sorties** l'accompagnent : pour chaque paire candidate et chacun des trois
régimes, `pipeline01_predictions.csv` porte le verdict, les six sous-scores, la
règle déclenchée et le motif de chaque refus. Chaque décision s'audite donc
ligne à ligne sans disposer de l'algorithme.

La méthode, elle, est réécrite dans `research/common/reference_impl.py`, sans
dépendance à la plateforme. Son accord avec ces sorties est mesuré dans le
notebook 1 : 100 % sur le blocking, 85,6 % sur les décisions. L'écart tient aux
politiques écrites à la main périmètre par périmètre, volontairement non
reproduites.

## Vérité terrain

Elle provient de `matching_pair_memory` : des décisions prises à la main sur
l'interface de review du projet, indexées par empreinte d'offre stable.

| Relation | Nombre | Sens |
|---|---:|---|
| `SAME_PRODUCT` | 179 | même produit strict |
| `NOT_SAME_PRODUCT` | 217 | produits distincts |
| `PRICE_COMPARABLE_GROUP` | 301 | variantes comparables en prix, pas identiques |

Sur 1721 décisions en mémoire, 755 concernent
deux offres de ce dataset ; après dédoublonnage il reste
**697 paires uniques**.

### Trois limites à énoncer dans le mémoire

1. **Fuite de labels.** Cette mémoire est aussi un composant du pipeline 1 : il
   la consulte pour trancher. Évaluer le pipeline 1 avec sa mémoire branchée
   revient à lui souffler les réponses. Les notebooks l'évaluent donc **à froid**
   (mémoire coupée), puis mesurent séparément le gain de la boucle humaine.
2. **Biais de sélection.** Une paire n'a été annotée que si le blocking du
   pipeline actuel l'a un jour proposée. Le rappel des pipelines rivaux est donc
   structurellement sous-estimé sur les paires qu'eux seuls trouvent. Ces
   paires-là alimentent la boucle d'annotation au lieu d'être comptées fausses.
3. **Bruit d'annotation.** 58 paires ont été annotées
   plusieurs fois ; 14 portent des verdicts contradictoires
   (24 % des ré-annotations). La décision la plus récente fait foi.
   C'est le plancher de bruit de toute mesure faite sur ce dataset : aucun
   pipeline ne peut être crédité d'une exactitude supérieure de façon fiable.

`reference_clusters.csv` n'est **pas** une vérité terrain : ces référentiels sont
une *sortie* du pipeline actuel, en partie issue de décisions automatiques. Ils
servent de point de comparaison au niveau entité, pas d'étalon.

## Reproductibilité

`manifest.json` porte les empreintes SHA-256 (16 premiers caractères) de chaque
fichier. Régénérer : `python research/dataset/build_dataset.py --version v1`.
