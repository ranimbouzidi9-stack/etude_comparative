"""Chargement du dataset commun gelé, partagé par les trois notebooks.

Aucun accès base : tout vient de research/dataset/<version>/. C'est ce qui rend
la comparaison entre pipelines reproductible et vérifiable.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = ROOT / "research" / "dataset"

# Relations de la vérité terrain
SAME = "SAME_PRODUCT"
NOT_SAME = "NOT_SAME_PRODUCT"
PRICE_GROUP = "PRICE_COMPARABLE_GROUP"


@dataclass
class Offer:
    """Une offre telle que le scraping l'a récoltée. Rien de plus."""
    offre_id: int
    site_id: int
    site_name: str
    scope: str
    role: str                       # "scope" | "context"
    canonical_category_code: str
    site_category_name: str | None
    site_category_url: str | None
    nom: str
    description: str | None
    marque: str | None
    marque_brute: str | None
    prix_original: float | None
    prix_promotion: float | None
    url_produit: str | None
    image: str | None
    offre_brute: dict = field(default_factory=dict)


@dataclass
class GoldPair:
    offre_a_id: int
    offre_b_id: int
    site_a_id: int
    site_b_id: int
    scope_a: str
    scope_b: str
    relation_type: str
    confidence: float
    n_annotations: int
    en_conflit: bool
    nom_a: str
    nom_b: str

    @property
    def key(self) -> tuple[int, int]:
        return (min(self.offre_a_id, self.offre_b_id), max(self.offre_a_id, self.offre_b_id))

    @property
    def is_match(self) -> bool:
        """Tâche primaire : identité produit stricte.

        PRICE_COMPARABLE_GROUP compte comme NON-match : ce sont des variantes
        comparables en prix, pas le même produit. C'est la définition retenue
        pour les trois pipelines.
        """
        return self.relation_type == SAME


@dataclass
class Dataset:
    version: str
    offers: list[Offer]
    gold: list[GoldPair]
    categories: list[dict]
    manifest: dict
    scopes: list[str]
    sites: list[int]

    def __post_init__(self):
        self._by_id = {o.offre_id: o for o in self.offers}
        self._gold_by_key = {g.key: g for g in self.gold}

    def offer(self, offre_id: int) -> Offer:
        return self._by_id[offre_id]

    def gold_for(self, a: int, b: int) -> GoldPair | None:
        return self._gold_by_key.get((min(a, b), max(a, b)))

    def in_scope(self, scope: str | None = None, site: int | None = None) -> list[Offer]:
        out = self.offers
        if scope:
            out = [o for o in out if o.scope == scope]
        if site is not None:
            out = [o for o in out if o.site_id == site]
        return out

    def cartesian_size(self, scope: str | None = None) -> int:
        """Nombre de paires inter-sites possibles : le dénominateur du blocking."""
        a = len(self.in_scope(scope, self.sites[0]))
        b = len(self.in_scope(scope, self.sites[1]))
        return a * b

    @property
    def gold_matches(self) -> list[GoldPair]:
        return [g for g in self.gold if g.is_match]


def _f(value: str) -> float | None:
    return float(value) if value not in (None, "", "None") else None


def load_dataset(version: str = "v1") -> Dataset:
    base = DATASET_ROOT / version
    if not base.exists():
        raise FileNotFoundError(
            f"Dataset {version} absent. Générer avec :\n"
            f"  python research/dataset/build_dataset.py --version {version}"
        )

    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))

    raw_by_id: dict[int, dict] = {}
    with (base / "offers_raw.jsonl").open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            raw_by_id[int(rec["offre_id"])] = rec.get("offre_brute") or {}

    offers = []
    with (base / "offers.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            oid = int(r["offre_id"])
            offers.append(Offer(
                offre_id=oid,
                site_id=int(r["site_id"]),
                site_name=r["site_name"],
                scope=r["scope"],
                role=r["role"],
                canonical_category_code=r["canonical_category_code"],
                site_category_name=r["site_category_name"] or None,
                site_category_url=r["site_category_url"] or None,
                nom=r["nom"],
                description=r["description"] or None,
                marque=r["marque"] or None,
                marque_brute=r["marque_brute"] or None,
                prix_original=_f(r["prix_original"]),
                prix_promotion=_f(r["prix_promotion"]),
                url_produit=r["url_produit"] or None,
                image=r["image"] or None,
                offre_brute=raw_by_id.get(oid, {}),
            ))

    gold = []
    with (base / "gold_pairs.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            gold.append(GoldPair(
                offre_a_id=int(r["offre_a_id"]),
                offre_b_id=int(r["offre_b_id"]),
                site_a_id=int(r["site_a_id"]),
                site_b_id=int(r["site_b_id"]),
                scope_a=r["scope_a"],
                scope_b=r["scope_b"],
                relation_type=r["relation_type"],
                confidence=float(r["confidence"]),
                n_annotations=int(r["n_annotations"]),
                en_conflit=r["en_conflit"] in ("True", "true", "1"),
                nom_a=r["nom_a"],
                nom_b=r["nom_b"],
            ))

    with (base / "categories.csv").open(encoding="utf-8", newline="") as f:
        categories = [dict(r) for r in csv.DictReader(f)]

    return Dataset(
        version=version,
        offers=offers,
        gold=gold,
        categories=categories,
        manifest=manifest,
        scopes=manifest["scopes"],
        sites=manifest["sites"],
    )


def load_reference_specs(version: str = "v1") -> dict[int, dict]:
    """Normalisation telle qu'elle est actuellement en base — contrôle seulement."""
    base = DATASET_ROOT / version
    out = {}
    with (base / "reference_specs.jsonl").open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            out[int(rec["offre_id"])] = rec.get("specs") or {}
    return out


def load_reference_clusters(version: str = "v1") -> list[dict]:
    base = DATASET_ROOT / version
    out = []
    with (base / "reference_clusters.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            r["offre_ids"] = json.loads(r["offre_ids"])
            out.append(r)
    return out


@dataclass
class FrozenPrediction:
    """Décision gelée du système en production, avec tout ce qu'il faut pour
    l'auditer sans disposer de son code."""
    offre_a_id: int
    offre_b_id: int
    scope: str
    status: str
    decision: str
    match_level: str
    score_total: float
    scores: dict
    auto_match_rule: str | None
    blocking: dict
    motifs: list

    @property
    def key(self) -> tuple[int, int]:
        return (min(self.offre_a_id, self.offre_b_id), max(self.offre_a_id, self.offre_b_id))

    @property
    def label(self) -> str:
        return {"AUTO_MATCH": "MATCH", "NO_MATCH": "NON_MATCH"}.get(self.status, "ABSTAIN")


def load_pipeline01_predictions(version: str = "v1", regime: str = "froid",
                                fichier: str = "pipeline01_predictions.csv"
                                ) -> list[FrozenPrediction]:
    """Décisions gelées du pipeline en production, pour un régime donné.

    Régimes : `froid` (aucune annotation — les chiffres officiels de l'étude),
    `memoire_complete` (toutes les annotations réinjectées),
    `generalisation` (60 % des annotations seulement).

    `fichier="pipeline01_predictions_run2.csv"` avec `regime="run2"` donne les
    décisions au scraping SUIVANT, mémoire appliquée seulement aux paires dont
    les empreintes ont survécu.
    """
    path = DATASET_ROOT / version / fichier
    out = []
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["regime"] != regime:
                continue
            out.append(FrozenPrediction(
                offre_a_id=int(r["offre_a_id"]),
                offre_b_id=int(r["offre_b_id"]),
                scope=r["scope"],
                status=r["status"],
                decision=r["decision"],
                match_level=r["match_level"],
                score_total=float(r["score_total"]),
                scores={
                    "nom": _f(r["score_nom_key"]), "nom_brut": _f(r["score_nom_brut"]),
                    "marque": _f(r["score_marque"]), "quantite": _f(r["score_quantite"]),
                    "categorie": _f(r["score_categorie"]), "type": _f(r["score_type_produit"]),
                    "attributs": _f(r["score_attributs"]),
                },
                auto_match_rule=r["auto_match_rule"] or None,
                blocking={
                    "force": r["blocking_strength"],
                    "similarite": _f(r["blocking_name_similarity"]),
                    "jaccard": _f(r["blocking_token_jaccard"]),
                    "inter_rayons": r["blocking_cross_scope"] in ("True", "true", "1"),
                    "ancetre_commun": r["common_ancestor_code"],
                    "code_a": r["canonical_a_code"], "code_b": r["canonical_b_code"],
                },
                motifs=json.loads(r["motifs"] or "[]"),
            ))
    return out


def load_pipeline01_specs(version: str = "v1") -> dict[int, dict]:
    """Champs normalisés produits par le pipeline en production (sortie gelée
    de l'étape 1). C'est l'entrée de l'implémentation de référence."""
    path = DATASET_ROOT / version / "pipeline01_specs.jsonl"
    out = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            out[int(rec["offre_id"])] = rec["specs"]
    return out


def load_kg_tables(version: str = "v1") -> dict[str, list[dict]]:
    """Base de connaissance du pipeline 1 (règles KG, politiques, alias)."""
    base = DATASET_ROOT / version / "kg"
    return {
        p.stem: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(base.glob("*.json"))
    }
