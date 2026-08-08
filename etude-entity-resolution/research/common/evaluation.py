"""Métriques communes aux trois pipelines de l'étude.

Chaque pipeline produit la même chose : un ensemble de paires candidates, puis
une décision par paire. Ce module transforme ça en chiffres comparables.

Deux familles de métriques, distinctes et complémentaires :

  1. Qualité du BLOCKING — combien de vrais appariements survivent au filtre, et
     à quel prix. Vocabulaire standard du record linkage (Christen 2012) :
     pairs completeness, reduction ratio, pairs quality.

  2. Qualité de la DÉCISION — précision / rappel / F1 sur l'identité produit.
     Mesurée sous deux régimes, parce qu'un pipeline qui sait s'abstenir ne se
     juge pas comme un pipeline qui tranche toujours.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from research.common.dataset import Dataset, GoldPair, PRICE_GROUP

MATCH = "MATCH"
NON_MATCH = "NON_MATCH"
ABSTAIN = "ABSTAIN"


@dataclass
class PairPrediction:
    """Verdict d'un pipeline sur une paire d'offres."""
    offre_a_id: int
    offre_b_id: int
    label: str                       # MATCH | NON_MATCH | ABSTAIN
    score: float | None = None
    detail: dict = field(default_factory=dict)

    @property
    def key(self) -> tuple[int, int]:
        return (min(self.offre_a_id, self.offre_b_id), max(self.offre_a_id, self.offre_b_id))


def from_frozen(frozen) -> list[PairPrediction]:
    """Convertit les décisions gelées du système en prédictions évaluables.

    Permet de faire passer le pipeline en production dans exactement les mêmes
    métriques que les pipelines écrits pour l'étude, sans disposer de son code.
    """
    return [
        PairPrediction(
            offre_a_id=f.offre_a_id,
            offre_b_id=f.offre_b_id,
            label=f.label,
            score=f.score_total,
            detail={
                "status": f.status,
                "decision": f.decision,
                "match_level": f.match_level,
                "auto_match_rule": f.auto_match_rule,
                "raison": (f.motifs[0]["attribut"] if f.motifs else None),
                "motifs": f.motifs,
                **{f"score_{k}": v for k, v in f.scores.items()},
            },
        )
        for f in frozen
    ]


def split_gold(ds: Dataset, test_ratio: float = 0.4, seed: int = 42) -> tuple[list[GoldPair], list[GoldPair]]:
    """Découpe la vérité terrain en apprentissage / test, stratifiée.

    Les trois notebooks DOIVENT appeler cette fonction avec les mêmes paramètres :
    c'est ce qui rend le régime « généralisation » comparable entre pipelines.
    La stratification porte sur (périmètre, relation) pour qu'aucune classe rare
    ne disparaisse d'un côté.
    """
    import random

    buckets: dict[tuple[str, str], list[GoldPair]] = defaultdict(list)
    for g in ds.gold:
        buckets[(g.scope_a, g.relation_type)].append(g)

    rng = random.Random(seed)
    train, test = [], []
    for key in sorted(buckets):
        group = sorted(buckets[key], key=lambda g: g.key)
        rng.shuffle(group)
        cut = int(round(len(group) * (1 - test_ratio)))
        train += group[:cut]
        test += group[cut:]
    return train, test


def _pr_f1(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "precision": round(precision, 4),
        "rappel": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp, "fp": fp, "fn": fn,
    }


def _gold_in_scope(ds: Dataset, scope: str | None) -> list[GoldPair]:
    if scope is None:
        return ds.gold
    return [g for g in ds.gold if scope in (g.scope_a, g.scope_b)]


# ══════════════════════════════════════════════════════════════════════════════
# 1. Qualité du blocking
# ══════════════════════════════════════════════════════════════════════════════

def blocking_report(
    candidates: list[tuple[int, int]],
    ds: Dataset,
    scope: str | None = None,
) -> dict:
    """Ce que le blocking retient, ce qu'il jette, et ce qu'il coûte.

    `candidates` : les paires proposées, dans n'importe quel ordre.
    """
    cand = {(min(a, b), max(a, b)) for a, b in candidates}
    gold = _gold_in_scope(ds, scope)
    gold_keys = {g.key for g in gold}
    match_keys = {g.key for g in gold if g.is_match}

    if scope is not None:
        scope_ids = {o.offre_id for o in ds.in_scope(scope)}
        cand = {k for k in cand if k[0] in scope_ids or k[1] in scope_ids}

    total = ds.cartesian_size(scope)
    retenus = len(cand)
    matches_retenus = len(match_keys & cand)
    labels_retenus = len(gold_keys & cand)

    return {
        "scope": scope or "TOUS",
        "paires_possibles": total,
        "paires_candidates": retenus,
        "reduction_ratio": round(1 - retenus / total, 6) if total else 0.0,
        "vrais_matchs_connus": len(match_keys),
        "vrais_matchs_retenus": matches_retenus,
        # Pairs completeness = rappel du blocking. C'est le plafond de rappel du
        # pipeline entier : ce qui est jeté ici ne peut plus jamais être retrouvé.
        "pairs_completeness": round(matches_retenus / len(match_keys), 4) if match_keys else None,
        "paires_annotees_retenues": labels_retenus,
        "paires_annotees_total": len(gold_keys),
        # Pairs quality sur le sous-ensemble annoté seulement : la majorité des
        # candidates n'ont pas de label, une PQ brute serait trompeuse.
        "pairs_quality_sur_annotees": (
            round(matches_retenus / labels_retenus, 4) if labels_retenus else None
        ),
        "candidates_non_annotees": retenus - labels_retenus,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 2. Qualité de la décision
# ══════════════════════════════════════════════════════════════════════════════

def pairwise_report(
    predictions: list[PairPrediction],
    ds: Dataset,
    scope: str | None = None,
    gold_subset: list[GoldPair] | None = None,
) -> dict:
    """Précision / rappel sur l'identité produit, évalués sur les paires annotées.

    Une paire annotée que le pipeline n'a jamais proposée compte comme NON_MATCH :
    ne pas générer une paire, c'est décider qu'elle n'en est pas une.

    `gold_subset` restreint l'évaluation à un sous-ensemble (régime
    « généralisation » : on évalue sur les paires que le pipeline n'a PAS vues).
    """
    by_key = {p.key: p for p in predictions}
    gold = gold_subset if gold_subset is not None else _gold_in_scope(ds, scope)
    if gold_subset is not None and scope:
        gold = [g for g in gold if scope in (g.scope_a, g.scope_b)]

    # ── régime AUTOMATIQUE : l'abstention vaut refus ──────────────────────────
    auto_tp = auto_fp = auto_fn = auto_tn = 0
    # ── régime DÉCISIF : on ne juge que les paires effectivement tranchées ────
    dec_tp = dec_fp = dec_fn = dec_tn = 0
    abstentions = 0
    confusion: Counter = Counter()
    erreurs: list[dict] = []

    for g in gold:
        pred = by_key.get(g.key)
        label = pred.label if pred else NON_MATCH
        confusion[(g.relation_type, label)] += 1

        if label == ABSTAIN:
            abstentions += 1

        decided_match = label == MATCH
        if g.is_match:
            if decided_match:
                auto_tp += 1
            else:
                auto_fn += 1
        else:
            if decided_match:
                auto_fp += 1
            else:
                auto_tn += 1

        if label != ABSTAIN:
            if g.is_match and decided_match:
                dec_tp += 1
            elif g.is_match:
                dec_fn += 1
            elif decided_match:
                dec_fp += 1
            else:
                dec_tn += 1

        if g.is_match and not decided_match:
            erreurs.append({
                "type": "manqué" if label == NON_MATCH else "envoyé en review",
                "a": g.offre_a_id, "b": g.offre_b_id,
                "nom_a": g.nom_a, "nom_b": g.nom_b,
                "score": pred.score if pred else None,
                "raison": (pred.detail or {}).get("raison") if pred else "jamais généré",
            })
        elif not g.is_match and decided_match:
            erreurs.append({
                "type": "faux match",
                "a": g.offre_a_id, "b": g.offre_b_id,
                "nom_a": g.nom_a, "nom_b": g.nom_b,
                "verite": g.relation_type,
                "score": pred.score if pred else None,
            })

    # Charge humaine : toutes les abstentions, y compris sur paires non annotées.
    abstentions_totales = sum(1 for p in predictions if p.label == ABSTAIN)
    matchs_totaux = sum(1 for p in predictions if p.label == MATCH)

    return {
        "scope": scope or "TOUS",
        "paires_annotees_evaluees": len(gold),
        "automatique": {**_pr_f1(auto_tp, auto_fp, auto_fn), "tn": auto_tn},
        "decisif": {**_pr_f1(dec_tp, dec_fp, dec_fn), "tn": dec_tn},
        "abstentions_sur_annotees": abstentions,
        "taux_abstention": round(abstentions / len(gold), 4) if gold else None,
        "abstentions_totales": abstentions_totales,
        "matchs_proposes_total": matchs_totaux,
        "confusion": {f"{k[0]}→{k[1]}": v for k, v in sorted(confusion.items())},
        "erreurs": erreurs,
    }


def price_group_report(predictions: list[PairPrediction], ds: Dataset) -> dict:
    """Le pipeline sait-il repérer les variantes comparables en prix ?

    Seul le pipeline actuel a nativement cette troisième classe. Pour les autres,
    elle sera vide — et c'est un résultat, pas un manque de mesure.
    """
    by_key = {p.key: p for p in predictions}
    vrais = [g for g in ds.gold if g.relation_type == PRICE_GROUP]
    detectes = sum(
        1 for g in vrais
        if (p := by_key.get(g.key)) and (p.detail or {}).get("match_level") == "PRICE_COMPARABLE_GROUP"
    )
    proposes = sum(
        1 for p in predictions
        if (p.detail or {}).get("match_level") == "PRICE_COMPARABLE_GROUP"
    )
    justes = sum(
        1 for g in ds.gold
        if (p := by_key.get(g.key))
        and (p.detail or {}).get("match_level") == "PRICE_COMPARABLE_GROUP"
        and g.relation_type == PRICE_GROUP
    )
    annotes_proposes = sum(
        1 for g in ds.gold
        if (p := by_key.get(g.key)) and (p.detail or {}).get("match_level") == "PRICE_COMPARABLE_GROUP"
    )
    return {
        "groupes_prix_annotes": len(vrais),
        "groupes_prix_detectes": detectes,
        "rappel": round(detectes / len(vrais), 4) if vrais else None,
        "precision_sur_annotees": round(justes / annotes_proposes, 4) if annotes_proposes else None,
        "proposes_total": proposes,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 3. Qualité des référentiels (niveau entité)
# ══════════════════════════════════════════════════════════════════════════════

def cluster_report(clusters: list[list[int]], ds: Dataset) -> dict:
    """Un référentiel = un produit du monde réel vu par plusieurs enseignes.

    La contrainte métier est dure : au plus UNE offre par enseigne dans un
    référentiel. Une violation signifie une sur-fusion (deux produits confondus).
    """
    tailles = Counter(len(c) for c in clusters)
    violations = []
    for c in clusters:
        par_site = Counter(ds.offer(oid).site_id for oid in c if oid in ds._by_id)
        if any(n > 1 for n in par_site.values()):
            violations.append({"offre_ids": c, "par_site": dict(par_site)})

    couvertes = {oid for c in clusters for oid in c}
    scope_offers = [o for o in ds.offers if o.role == "scope"]

    # Cohérence avec la vérité terrain : deux offres annotées SAME_PRODUCT
    # devraient finir dans le même référentiel, deux offres annotées
    # NOT_SAME_PRODUCT dans des référentiels différents.
    cluster_of: dict[int, int] = {}
    for idx, c in enumerate(clusters):
        for oid in c:
            cluster_of[oid] = idx

    same_ok = same_ko = diff_ok = diff_ko = 0
    for g in ds.gold:
        ca, cb = cluster_of.get(g.offre_a_id), cluster_of.get(g.offre_b_id)
        ensemble = ca is not None and ca == cb
        if g.is_match:
            same_ok += ensemble
            same_ko += not ensemble
        else:
            diff_ko += ensemble
            diff_ok += not ensemble

    return {
        "referentiels": len(clusters),
        "offres_couvertes": len(couvertes),
        "offres_scope": len(scope_offers),
        "taux_couverture": round(len(couvertes) / len(scope_offers), 4) if scope_offers else None,
        "distribution_tailles": dict(sorted(tailles.items())),
        "violations_une_offre_par_site": len(violations),
        "exemples_violations": violations[:5],
        "coherence_verite_terrain": {
            "memes_produits_regroupes": same_ok,
            "memes_produits_separes": same_ko,
            "produits_distincts_separes": diff_ok,
            "produits_distincts_fusionnes": diff_ko,
        },
    }


# ══════════════════════════════════════════════════════════════════════════════
# 4. Résultats partagés entre notebooks
# ══════════════════════════════════════════════════════════════════════════════

def save_results(pipeline: str, payload: dict) -> str:
    """Dépose les résultats d'un pipeline pour le notebook de synthèse."""
    import json
    from pathlib import Path

    out = Path(__file__).resolve().parents[1] / "results"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{pipeline}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return str(path)


def load_results(pipeline: str) -> dict:
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "results" / f"{pipeline}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def connected_components(edges: list[tuple[int, int]]) -> list[list[int]]:
    """Composantes connexes — la façon dont le pipeline actuel forme ses clusters."""
    adj: dict[int, set[int]] = defaultdict(set)
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)

    seen: set[int] = set()
    out = []
    for start in adj:
        if start in seen:
            continue
        stack, comp = [start], []
        seen.add(start)
        while stack:
            node = stack.pop()
            comp.append(node)
            for nxt in adj[node]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        out.append(sorted(comp))
    return out
