"""Pipeline 3 — Appariement par plongements sémantiques.

Troisième famille de l'étude. Le pipeline 1 encode la connaissance à la main, le
pipeline 2 l'estime statistiquement champ par champ ; celui-ci ne manipule ni
règles ni champs. Il projette chaque titre dans un espace vectoriel où la
proximité géométrique est censée traduire la proximité de sens, puis mesure des
angles.

C'est l'approche qui domine la littérature récente en *entity matching*
(DeepMatcher, Ditto, et leurs descendants). Son intérêt ici est précis : elle ne
dépend d'aucun vocabulaire partagé entre les deux enseignes. « Thon entier » et
« Miettes de thon » ne partagent aucun mot discriminant, mais se retrouvent
voisins dans l'espace du modèle.

Les vecteurs sont **pré-calculés et livrés avec le dataset** : ce module ne
dépend que de numpy. Le modèle utilisé est
`paraphrase-multilingual-MiniLM-L12-v2`, un encodeur multilingue de 384
dimensions, jamais entraîné sur ces données.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from research.common.dataset import DATASET_ROOT, Dataset
from research.common.evaluation import ABSTAIN, MATCH, NON_MATCH, PairPrediction


# ══════════════════════════════════════════════════════════════════════════════
# Chargement des vecteurs
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Plongements:
    vecteurs: np.ndarray                 # (n, d), déjà normalisés
    index_par_offre: dict[int, int]
    modele: str
    dimension: int

    def de(self, offre_id: int) -> np.ndarray:
        return self.vecteurs[self.index_par_offre[offre_id]]

    def cosinus(self, a: int, b: int) -> float:
        return float(self.de(a) @ self.de(b))


def charger_plongements(version: str = "v1") -> Plongements:
    base = DATASET_ROOT / version
    vecteurs = np.load(base / "embeddings.npy")
    manifeste = json.loads((base / "embeddings_manifest.json").read_text(encoding="utf-8"))
    return Plongements(
        vecteurs=vecteurs,
        index_par_offre={int(oid): i for i, oid in enumerate(manifeste["offre_ids"])},
        modele=manifeste["modele"],
        dimension=int(manifeste["dimension"]),
    )


# ══════════════════════════════════════════════════════════════════════════════
# Blocking sémantique — plus proches voisins
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class CandidatNeuronal:
    offre_a_id: int
    offre_b_id: int
    cosinus: float
    rang: int                            # rang du voisin pour l'offre A


def blocking(ds: Dataset, plongements: Plongements, scope: str,
             k: int = 10, seuil_minimal: float = 0.55) -> tuple[list[CandidatNeuronal], dict]:
    """Pour chaque offre d'une enseigne, ses `k` plus proches voisines chez l'autre.

    C'est un blocking **approché** : là où le pipeline 1 exige une égalité
    exacte sur un triplet, celui-ci n'exige rien — il classe. Une divergence
    d'écriture de la quantité ne fait donc plus perdre la paire, ce qui est
    précisément la faiblesse qu'on cherchait à corriger.

    Le coût est symétrique : rien n'empêche deux produits différents mais
    décrits pareil de se retrouver voisins.
    """
    site_a, site_b = ds.sites
    codes = {o.canonical_category_code for o in ds.in_scope(scope)}
    parent = scope.rsplit(".", 1)[0] if "." in scope else None
    if parent:
        codes.add(parent)

    a = [o.offre_id for o in ds.offers
         if o.site_id == site_a and o.canonical_category_code in codes]
    b = [o.offre_id for o in ds.offers
         if o.site_id == site_b and o.canonical_category_code in codes]
    if not a or not b:
        return [], {"offres_a": len(a), "offres_b": len(b), "candidates": 0}

    va = plongements.vecteurs[[plongements.index_par_offre[i] for i in a]]
    vb = plongements.vecteurs[[plongements.index_par_offre[i] for i in b]]
    similarites = va @ vb.T                       # vecteurs normalisés → cosinus

    k_effectif = min(k, len(b))
    voisins = np.argpartition(-similarites, k_effectif - 1, axis=1)[:, :k_effectif]

    sortie = []
    for i, ligne in enumerate(voisins):
        ordonnes = sorted(ligne, key=lambda j: -similarites[i, j])
        for rang, j in enumerate(ordonnes, start=1):
            score = float(similarites[i, j])
            if score < seuil_minimal:
                continue
            sortie.append(CandidatNeuronal(a[i], b[j], round(score, 5), rang))

    return sortie, {
        "offres_a": len(a), "offres_b": len(b), "k": k_effectif,
        "seuil_minimal": seuil_minimal, "candidates": len(sortie),
        "comparaisons": len(a) * len(b),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Décision — mélange à deux composantes sur le cosinus
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ModeleCosinus:
    """Deux gaussiennes sur l'axe des similarités : les vraies paires, les fausses."""
    p: float
    mu_match: float
    sigma_match: float
    mu_non: float
    sigma_non: float
    iterations: int = 0
    log_vraisemblance: list[float] = field(default_factory=list)

    def proba_match(self, x: float | np.ndarray):
        a = self.p * _densite(x, self.mu_match, self.sigma_match)
        b = (1 - self.p) * _densite(x, self.mu_non, self.sigma_non)
        return a / np.maximum(a + b, 1e-300)


def _densite(x, mu, sigma):
    sigma = max(sigma, 1e-4) if np.isscalar(sigma) else np.maximum(sigma, 1e-4)
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))


def ajuster_melange(cosinus: np.ndarray, p_max: float,
                    iterations: int = 300, tolerance: float = 1e-9) -> ModeleCosinus:
    """Sépare les deux populations sans aucune étiquette.

    Même principe que l'espérance-maximisation du notebook 2, mais sur une seule
    variable continue au lieu d'un vecteur de niveaux d'accord. Et la même borne
    structurelle : une offre d'une enseigne correspond au plus à une offre de
    l'autre, donc la proportion de vraies paires est bornée.
    """
    x = np.asarray(cosinus, dtype=np.float64)
    n = len(x)

    # Amorçage par les quantiles : la composante « vraies paires » vit dans le
    # haut de la distribution des similarités.
    seuil = np.quantile(x, 1 - min(p_max, 0.5))
    haut, bas = x[x >= seuil], x[x < seuil]
    modele = ModeleCosinus(
        p=min(p_max, 0.5),
        mu_match=float(haut.mean()) if len(haut) else float(x.max()),
        sigma_match=float(haut.std()) or 0.05,
        mu_non=float(bas.mean()) if len(bas) else float(x.min()),
        sigma_non=float(bas.std()) or 0.1,
    )

    historique = []
    for _ in range(iterations):
        a = modele.p * _densite(x, modele.mu_match, modele.sigma_match)
        b = (1 - modele.p) * _densite(x, modele.mu_non, modele.sigma_non)
        total = np.maximum(a + b, 1e-300)
        g = a / total
        historique.append(float(np.log(total).sum()))

        somme = g.sum()
        if somme < 1e-9 or (n - somme) < 1e-9:
            break
        modele = ModeleCosinus(
            p=min(float(somme / n), p_max),
            mu_match=float((g * x).sum() / somme),
            sigma_match=float(np.sqrt(max((g * (x - (g * x).sum() / somme) ** 2).sum() / somme, 1e-8))),
            mu_non=float(((1 - g) * x).sum() / (n - somme)),
            sigma_non=float(np.sqrt(max(((1 - g) * (x - ((1 - g) * x).sum() / (n - somme)) ** 2).sum()
                                        / (n - somme), 1e-8))),
            iterations=len(historique),
            log_vraisemblance=historique,
        )
        if len(historique) > 1 and abs(historique[-1] - historique[-2]) < tolerance * abs(historique[-2]):
            break

    return modele


def seuils_par_taux_erreur(modele: ModeleCosinus, cosinus: np.ndarray,
                           mu: float = 0.10, lam: float = 0.10) -> tuple[float, float]:
    """Mêmes deux seuils que dans le notebook 2, appliqués au cosinus."""
    x = np.sort(np.asarray(cosinus, dtype=np.float64))[::-1]
    probas = modele.proba_match(x)
    if len(x) == 0:
        return 1.0, 0.0

    # On descend l'axe des similarités et on s'arrête à la PREMIÈRE violation du
    # taux d'erreur : c'est le plus long préfixe admissible qui compte, pas le
    # dernier indice qui satisfait la condition quelque part plus bas.
    faux = np.cumsum(1 - probas)
    rangs = np.arange(1, len(x) + 1)
    violations = np.nonzero(faux / rangs > mu)[0]
    fin = int(violations[0]) if len(violations) else len(x)
    haut = float(x[max(fin - 1, 0)])

    total_vrais = max(probas.sum(), 1e-9)
    x_croissant = x[::-1]
    perdus = np.cumsum(probas[::-1])
    violations_bas = np.nonzero(perdus / total_vrais > lam)[0]
    fin_bas = int(violations_bas[0]) if len(violations_bas) else len(x)
    bas = float(x_croissant[max(fin_bas - 1, 0)])

    if bas >= haut:
        milieu = (bas + haut) / 2
        haut, bas = milieu + 0.02, milieu - 0.02
    return haut, bas


def seuils_par_etiquettes(candidats, cosinus, etiquettes, lam: float = 0.05):
    """Seuils choisis sur les seules paires d'apprentissage (régime supervisé)."""
    annotees = [
        (c, etiquettes[(min(cand.offre_a_id, cand.offre_b_id),
                        max(cand.offre_a_id, cand.offre_b_id))])
        for cand, c in zip(candidats, cosinus)
        if (min(cand.offre_a_id, cand.offre_b_id),
            max(cand.offre_a_id, cand.offre_b_id)) in etiquettes
    ]
    if not annotees:
        return 1.0, 0.0
    annotees.sort(key=lambda t: -t[0])
    positifs = sum(1 for _, y in annotees if y) or 1
    tp = fp = 0
    meilleur, haut = -1.0, annotees[0][0]
    for score, positif in annotees:
        tp += positif
        fp += not positif
        precision, rappel = tp / (tp + fp), tp / positifs
        f1 = 2 * precision * rappel / (precision + rappel) if (precision + rappel) else 0.0
        if f1 > meilleur:
            meilleur, haut = f1, score
    scores_positifs = sorted(s for s, y in annotees if y)
    bas = scores_positifs[max(0, int(lam * len(scores_positifs)) - 1)] if scores_positifs else haut
    if bas >= haut:
        bas = haut - 0.02
    return haut, bas


def voisins_reciproques(candidats: list[CandidatNeuronal]) -> set[tuple[int, int]]:
    """Paires où chacune est la plus proche voisine de l'autre.

    C'est la règle de décision naturelle d'un espace de plongements, et elle ne
    demande aucun seuil : elle encode directement la contrainte du problème —
    une offre correspond au plus à une offre de l'autre enseigne. Un produit ne
    peut pas être le meilleur candidat de deux offres concurrentes.
    """
    meilleur_pour_a: dict[int, tuple[float, int]] = {}
    meilleur_pour_b: dict[int, tuple[float, int]] = {}
    for c in candidats:
        if c.cosinus > meilleur_pour_a.get(c.offre_a_id, (-1.0, 0))[0]:
            meilleur_pour_a[c.offre_a_id] = (c.cosinus, c.offre_b_id)
        if c.cosinus > meilleur_pour_b.get(c.offre_b_id, (-1.0, 0))[0]:
            meilleur_pour_b[c.offre_b_id] = (c.cosinus, c.offre_a_id)

    return {
        (a, b) for a, (_, b) in meilleur_pour_a.items()
        if meilleur_pour_b.get(b, (None, None))[1] == a
    }


def decider_reciproque(candidats: list[CandidatNeuronal], plancher: float = 0.75,
                       marge_revue: float = 0.10,
                       garde_quantite: dict[int, float | None] | None = None
                       ) -> list[PairPrediction]:
    """Décision sans seuil appris : réciprocité des plus proches voisins.

    * **lien** — les deux offres sont mutuellement les plus proches, et leur
      similarité dépasse un plancher ;
    * **revue** — forte similarité mais pas de réciprocité : un des deux côtés
      préfère quelqu'un d'autre, c'est exactement le cas douteux ;
    * **non-lien** — le reste.

    Aucune étiquette n'intervient. Le plancher reste un choix, mais c'est le
    seul, et le tableau de sensibilité du notebook en montre l'effet.
    """
    reciproques = voisins_reciproques(candidats)
    predictions = []
    for c in candidats:
        motif = None
        etiquette = None

        if garde_quantite is not None:
            qa, qb = garde_quantite.get(c.offre_a_id), garde_quantite.get(c.offre_b_id)
            if qa is not None and qb is not None and abs(qa - qb) / max(qa, qb, 1e-9) > 0.02:
                etiquette, motif = NON_MATCH, "contenances différentes"

        if etiquette is None:
            est_reciproque = (c.offre_a_id, c.offre_b_id) in reciproques
            if est_reciproque and c.cosinus >= plancher:
                etiquette = MATCH
            elif c.cosinus >= plancher - marge_revue:
                etiquette, motif = ABSTAIN, ("pas de réciprocité" if not est_reciproque
                                             else "similarité insuffisante")
            else:
                etiquette = NON_MATCH

        predictions.append(PairPrediction(
            offre_a_id=c.offre_a_id, offre_b_id=c.offre_b_id,
            label=etiquette, score=c.cosinus,
            detail={
                "status": {MATCH: "AUTO_MATCH", NON_MATCH: "NO_MATCH"}.get(etiquette, "REVIEW"),
                "decision": {MATCH: "LIEN_RECIPROQUE", NON_MATCH: "NON_LIEN"}.get(etiquette, "REVUE"),
                "match_level": "STRICT_PRODUCT" if etiquette == MATCH else "NONE",
                "cosinus": c.cosinus, "rang_voisin": c.rang,
                "reciproque": (c.offre_a_id, c.offre_b_id) in reciproques,
                "raison": motif,
            },
        ))
    return predictions


def decider(candidats: list[CandidatNeuronal], haut: float, bas: float,
            garde_quantite: dict[int, float | None] | None = None) -> list[PairPrediction]:
    """Trois sorties, comme les deux autres pipelines.

    `garde_quantite` active la variante avec garde-fou numérique : deux offres
    dont les contenances connues diffèrent sont refusées quelle que soit leur
    proximité sémantique. C'est le correctif de la cécité aux quantités.
    """
    predictions = []
    for c in candidats:
        etiquette, motif = None, None
        if garde_quantite is not None:
            qa, qb = garde_quantite.get(c.offre_a_id), garde_quantite.get(c.offre_b_id)
            if qa is not None and qb is not None:
                if abs(qa - qb) / max(qa, qb, 1e-9) > 0.02:
                    etiquette, motif = NON_MATCH, "contenances différentes"

        if etiquette is None:
            if c.cosinus >= haut:
                etiquette = MATCH
            elif c.cosinus <= bas:
                etiquette = NON_MATCH
            else:
                etiquette = ABSTAIN

        predictions.append(PairPrediction(
            offre_a_id=c.offre_a_id, offre_b_id=c.offre_b_id,
            label=etiquette, score=c.cosinus,
            detail={
                "status": {MATCH: "AUTO_MATCH", NON_MATCH: "NO_MATCH"}.get(etiquette, "REVIEW"),
                "decision": {MATCH: "LIEN_SEMANTIQUE", NON_MATCH: "NON_LIEN"}.get(etiquette, "REVUE"),
                "match_level": "STRICT_PRODUCT" if etiquette == MATCH else "NONE",
                "cosinus": c.cosinus, "rang_voisin": c.rang, "raison": motif,
            },
        ))
    return predictions


def diagnostic_quantite(ds: Dataset, plongements: Plongements,
                        quantites: dict[int, float | None]) -> dict:
    """Mesure la cécité du modèle aux contenances.

    Compare la similarité cosinus des paires de même contenance à celle des
    paires de contenances différentes, à titres également proches. Si l'écart
    est faible, le modèle ne voit pas la différence entre un litre et cinq
    litres — ce qui est rédhibitoire pour comparer des prix.
    """
    memes, differentes = [], []
    for scope in ds.scopes:
        site_a, site_b = ds.sites
        a = [o.offre_id for o in ds.in_scope(scope, site_a)]
        b = [o.offre_id for o in ds.in_scope(scope, site_b)]
        for ia in a:
            qa = quantites.get(ia)
            if qa is None:
                continue
            for ib in b:
                qb = quantites.get(ib)
                if qb is None:
                    continue
                cos = plongements.cosinus(ia, ib)
                if cos < 0.75:
                    continue                     # on ne regarde que les titres proches
                if abs(qa - qb) / max(qa, qb) <= 0.02:
                    memes.append(cos)
                else:
                    differentes.append(cos)
    return {
        "paires_meme_contenance": len(memes),
        "paires_contenance_differente": len(differentes),
        "cosinus_moyen_meme_contenance": round(float(np.mean(memes)), 4) if memes else None,
        "cosinus_moyen_contenance_differente": round(float(np.mean(differentes)), 4) if differentes else None,
        "ecart": (round(float(np.mean(memes) - np.mean(differentes)), 4)
                  if memes and differentes else None),
    }
