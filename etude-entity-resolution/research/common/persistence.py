"""Persistance des décisions humaines entre deux scrapings.

Un pipeline de surveillance de prix ne tourne pas une fois : il repasse sur les
mêmes catalogues, semaine après semaine. Entre deux passages, les identifiants
techniques des offres changent, les prix bougent, les enseignes réécrivent des
titres. La question qui décide de la valeur réelle d'une annotation n'est donc
pas « aide-t-elle sur les autres paires ? » mais :

    **une décision prise par un humain au run N est-elle encore appliquée au
    run N+1 ?**

Le pipeline 1 y répond par une **empreinte d'offre** : un hachage des champs
bruts, stable d'un scraping à l'autre, sous lequel la décision est rangée. Les
pipelines 2 et 3 n'ont rien de tel — ils recalculent, et leur verdict suit les
données.

Ce module reconstruit l'empreinte au niveau méthode (sans dépendre de la
plateforme), simule des scrapings successifs réalistes, et mesure ce qui survit.
"""

from __future__ import annotations

import hashlib
import random
import re
import unicodedata
from dataclasses import dataclass, replace

from research.common.dataset import Dataset, Offer

# ══════════════════════════════════════════════════════════════════════════════
# L'empreinte d'offre
# ══════════════════════════════════════════════════════════════════════════════

def _normaliser(valeur: str | None) -> str:
    if not valeur:
        return ""
    t = str(valeur).lower().replace("’", "'").replace("‘", "'").replace("œ", "oe")
    t = unicodedata.normalize("NFKD", t)
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _premier(source: dict, cles: list[str]) -> str:
    if not isinstance(source, dict):
        return ""
    for cle in cles:
        valeur = source.get(cle)
        if valeur not in (None, "", [], {}):
            return str(valeur)
    return ""


#: Les six composantes de l'identité d'une offre. Le PRIX n'en fait pas partie —
#: c'est justement ce qu'on surveille, il doit pouvoir bouger sans casser
#: l'identité. Le rayon non plus : c'est une métadonnée de rangement, l'y mettre
#: rendait l'empreinte instable à chaque correction de catégorie.
COMPOSANTES = ("site", "url", "ean", "nom", "marque", "description")


def cle_identite(offre: Offer) -> str:
    """Chaîne d'identité de l'offre, avant hachage.

    L'ordre des composantes fait partie de la définition : le changer change
    toutes les empreintes et invalide la mémoire existante.
    """
    brute = offre.offre_brute if isinstance(offre.offre_brute, dict) else {}
    composantes = (
        ("site", str(offre.site_id or "")),
        ("url", _normaliser(offre.url_produit or _premier(
            brute, ["url_produit", "product_url", "url", "link", "href"]))),
        ("ean", _normaliser(_premier(brute, [
            "ean", "gtin", "barcode", "code_barres", "codebarre", "code_barre",
            "reference", "sku"]))),
        ("nom_raw", _normaliser(offre.nom)),
        # La colonne marque, pas celle du payload brut : c'est ce qu'utilise la
        # plateforme, et l'intervertir change toutes les empreintes.
        ("marque_raw", _normaliser(offre.marque)),
        ("description_raw", _normaliser(offre.description)),
    )
    return "||".join(f"{cle}={valeur}" for cle, valeur in composantes)


def empreinte(offre: Offer) -> str:
    return hashlib.sha256(cle_identite(offre).encode("utf-8")).hexdigest()


# ══════════════════════════════════════════════════════════════════════════════
# Simulation d'un scraping suivant
# ══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class Scenario:
    code: str
    libelle: str
    explication: str
    #: probabilité qu'une offre donnée subisse la perturbation
    proportion: float


SCENARIOS = [
    Scenario("prix", "Le prix change",
             "Le cas de loin le plus fréquent : c'est ce que la plateforme "
             "surveille. Aucun autre champ ne bouge.", 1.0),
    Scenario("promo_titre", "Un bandeau promotionnel s'ajoute au titre",
             "« PROMO », « NOUVEAU », « -20% » collés devant le titre par "
             "l'enseigne pendant une opération commerciale.", 0.15),
    Scenario("description", "La description est réécrite",
             "Les fiches produit sont retouchées régulièrement : reformulation, "
             "ajout d'une mention, correction d'une coquille.", 0.20),
    Scenario("url", "L'URL du produit change",
             "Refonte du site, changement de structure d'URL, ajout d'un "
             "identifiant. Rare mais massif quand ça arrive.", 0.05),
    Scenario("realiste", "Mélange réaliste",
             "Tous les effets ci-dessus combinés avec leurs fréquences "
             "respectives, plus 3 % d'offres qui disparaissent du catalogue.", 1.0),
]

_BANDEAUX = ("promo ", "nouveau ", "-20% ", "offre speciale ", "destockage ")


def simuler_scraping_suivant(ds: Dataset, scenario: str, graine: int = 7) -> dict[int, Offer]:
    """Fabrique l'état des mêmes offres au scraping suivant.

    Les perturbations ne sont pas inventées : ce sont celles qu'on observe entre
    deux passages sur un catalogue e-commerce. Le tirage est reproductible.
    """
    rng = random.Random(graine)
    suivant: dict[int, Offer] = {}

    for o in ds.offers:
        nom, description, url = o.nom, o.description, o.url_produit
        prix = o.prix_original

        if scenario in ("prix", "realiste"):
            # ±15 % de variation, ce que donne une semaine de promotions
            if prix:
                prix = round(prix * (1 + rng.uniform(-0.15, 0.15)), 3)

        if scenario == "promo_titre" or (scenario == "realiste" and rng.random() < 0.15):
            nom = rng.choice(_BANDEAUX).upper() + (nom or "")

        if scenario == "description" or (scenario == "realiste" and rng.random() < 0.20):
            description = ((description or "") + " Disponible en magasin.").strip()

        if scenario == "url" or (scenario == "realiste" and rng.random() < 0.05):
            url = f"{url}?v=2" if url else url

        if scenario == "realiste" and rng.random() < 0.03:
            continue                      # offre retirée du catalogue

        suivant[o.offre_id] = replace(
            o, nom=nom, description=description, url_produit=url, prix_original=prix,
        )
    return suivant


# ══════════════════════════════════════════════════════════════════════════════
# Mesures
# ══════════════════════════════════════════════════════════════════════════════

def survie_des_empreintes(ds: Dataset, suivant: dict[int, Offer]) -> dict:
    """Part des offres dont l'identité est préservée au scraping suivant."""
    avant = {o.offre_id: empreinte(o) for o in ds.offers}
    stables = disparues = cassees = 0
    for oid, fp in avant.items():
        if oid not in suivant:
            disparues += 1
        elif empreinte(suivant[oid]) == fp:
            stables += 1
        else:
            cassees += 1
    total = len(avant)
    return {
        "offres": total,
        "empreintes_stables": stables,
        "empreintes_cassees": cassees,
        "offres_disparues": disparues,
        "taux_stabilite": round(stables / total, 4) if total else None,
    }


def survie_des_decisions(ds: Dataset, suivant: dict[int, Offer],
                         decisions: list | None = None) -> dict:
    """Part des décisions humaines encore applicables au scraping suivant.

    Une décision est rangée sous le couple d'empreintes des deux offres. Elle
    reste applicable si les DEUX empreintes survivent — casser un seul côté
    suffit à perdre l'annotation.
    """
    annotations = decisions if decisions is not None else ds.gold
    avant = {o.offre_id: empreinte(o) for o in ds.offers}

    retrouvees = perdues_titre = perdues_disparition = 0
    exemples = []
    for g in annotations:
        cotes = []
        for oid in (g.offre_a_id, g.offre_b_id):
            if oid not in suivant:
                cotes.append("disparue")
            elif empreinte(suivant[oid]) == avant[oid]:
                cotes.append("stable")
            else:
                cotes.append("cassee")
        if all(c == "stable" for c in cotes):
            retrouvees += 1
        elif "disparue" in cotes:
            perdues_disparition += 1
        else:
            perdues_titre += 1
            if len(exemples) < 5:
                exemples.append({"nom_a": g.nom_a, "nom_b": g.nom_b,
                                 "relation": g.relation_type, "cotes": cotes})

    total = len(annotations)
    return {
        "decisions": total,
        "decisions_retrouvees": retrouvees,
        "perdues_identite_modifiee": perdues_titre,
        "perdues_offre_disparue": perdues_disparition,
        "taux_survie": round(retrouvees / total, 4) if total else None,
        "exemples_perdues": exemples,
    }


def memoire_apres_rescraping(ds: Dataset, suivant: dict[int, Offer],
                             annotations=None) -> dict[tuple[int, int], dict]:
    """La mémoire telle qu'elle s'appliquera au scraping suivant.

    Une annotation n'est retrouvée que si les DEUX empreintes ont survécu. C'est
    la différence entre « la décision existe en base » et « le système sait la
    rattacher aux offres qu'il vient de scraper ».
    """
    avant = {o.offre_id: empreinte(o) for o in ds.offers}
    memoire = {}
    for g in (annotations if annotations is not None else ds.gold):
        if all(oid in suivant and empreinte(suivant[oid]) == avant[oid]
               for oid in (g.offre_a_id, g.offre_b_id)):
            memoire[g.key] = {"relation_type": g.relation_type,
                              "confidence": g.confidence, "reason": "mémoire retrouvée"}
    return memoire


def churn_des_verdicts(avant: list, apres: list, ds: Dataset,
                       seulement_annotees: bool = True) -> dict:
    """Instabilité d'un pipeline sans mémoire : combien de verdicts changent ?

    Compare les décisions du même pipeline sur deux scrapings successifs. Un
    pipeline qui recalcule tout est à la merci de la moindre dérive des données ;
    le nombre de verdicts qui basculent mesure ce coût.
    """
    par_paire_avant = {p.key: p.label for p in avant}
    par_paire_apres = {p.key: p.label for p in apres}
    annotees = {g.key for g in ds.gold}

    cles = set(par_paire_avant) | set(par_paire_apres)
    if seulement_annotees:
        cles &= annotees

    identiques = bascules = apparues = disparues = 0
    transitions: dict[tuple[str, str], int] = {}
    for cle in cles:
        a, b = par_paire_avant.get(cle), par_paire_apres.get(cle)
        if a is None:
            apparues += 1
        elif b is None:
            disparues += 1
        elif a == b:
            identiques += 1
        else:
            bascules += 1
            transitions[(a, b)] = transitions.get((a, b), 0) + 1

    comparables = identiques + bascules
    return {
        "paires_comparees": comparables,
        "verdicts_identiques": identiques,
        "verdicts_bascules": bascules,
        "paires_apparues": apparues,
        "paires_disparues": disparues,
        "taux_stabilite": round(identiques / comparables, 4) if comparables else None,
        "transitions": [{"de": a, "vers": b, "paires": n}
                        for (a, b), n in sorted(transitions.items(), key=lambda x: -x[1])],
    }
