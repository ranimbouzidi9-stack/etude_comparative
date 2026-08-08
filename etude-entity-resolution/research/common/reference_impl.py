"""Implémentation de référence de la méthode d'appariement guidée par la connaissance.

Ce module ne dépend d'aucun code de la plateforme. Il implémente la **méthode
publiée** — clé de bloc, score composite, moteur de politiques, cascade de
décision, construction des référentiels — à partir de deux sources de données
livrées avec l'étude :

  * `pipeline01_specs.jsonl` — les champs normalisés, sortie de l'étape 1 ;
  * `kg/variant_policies.json` et `kg/lexiques.json` — la connaissance métier.

Ce qui est reproduit ici est la méthode générique, celle qui se décrit dans un
mémoire. Ce qui ne l'est pas, volontairement :

  * les sept couches de politiques écrites à la main périmètre par périmètre
    (crémerie, dentaire, huiles, sauces, conserves, rasage, épicerie sucrée) ;
  * les promotions d'auto-appariement dérivées de ces couches ;
  * l'assouplissement `AUTO_MATCH_STRICT_RELAXED_SAFE` et la confirmation par
    le prix.

L'écart entre cette implémentation et les décisions gelées du système mesure
donc exactement **ce qu'apportent les réglages manuels par périmètre**. C'est
un résultat de l'étude, pas un défaut de l'implémentation.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

from research.common.dataset import DATASET_ROOT, Dataset
from research.common.evaluation import ABSTAIN, MATCH, NON_MATCH, PairPrediction

# ══════════════════════════════════════════════════════════════════════════════
# Similarité textuelle
# ══════════════════════════════════════════════════════════════════════════════

_MOT = re.compile(r"[a-z0-9]+")


def normaliser_texte(valeur: str | None) -> str:
    if not valeur:
        return ""
    v = str(valeur).lower()
    v = unicodedata.normalize("NFKD", v)
    v = "".join(c for c in v if not unicodedata.combining(c))
    v = v.replace("œ", "oe").replace("æ", "ae")
    return " ".join(_MOT.findall(v))


def jetons(valeur: str | None) -> set[str]:
    return {t for t in normaliser_texte(valeur).split() if len(t) >= 2}


def jaccard(a: str | None, b: str | None) -> float:
    ja, jb = jetons(a), jetons(b)
    if not ja and not jb:
        return 1.0
    if not ja or not jb:
        return 0.0
    return len(ja & jb) / len(ja | jb)


def similarite_sequence(a: str | None, b: str | None) -> float:
    na, nb = normaliser_texte(a), normaliser_texte(b)
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    return SequenceMatcher(None, na, nb).ratio()


def similarite_nom(a: str | None, b: str | None) -> float:
    """La similarité retenue est le maximum des deux mesures.

    Elles échouent sur des cas différents : la similarité de séquence encaisse
    mal les inversions de mots, Jaccard ignore l'ordre mais punit les titres de
    longueurs très différentes.
    """
    return max(similarite_sequence(a, b), jaccard(a, b))


# ══════════════════════════════════════════════════════════════════════════════
# Connaissance métier chargée depuis les données
# ══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class PolitiqueVariante:
    """Consigne métier attachée à un attribut, pour un périmètre donné."""
    motif_categorie: str
    attribut: str
    politique_valeur_differente: str
    politique_valeur_absente: str
    groupe_prix_autorise: bool


@dataclass
class Connaissance:
    politiques: dict[tuple[str, str], PolitiqueVariante] = field(default_factory=dict)
    jetons_risques: set[str] = field(default_factory=set)

    def politique(self, code_categorie: str | None, attribut: str) -> PolitiqueVariante:
        """Résolution par spécificité : périmètre exact, puis ancêtre le plus
        proche, puis règle globale `*`, puis inconnu."""
        if code_categorie:
            candidats = [
                motif for (motif, attr) in self.politiques
                if attr == attribut and motif != "*"
                and (code_categorie == motif or code_categorie.startswith(motif + "."))
            ]
            if candidats:
                return self.politiques[(max(candidats, key=len), attribut)]
        if ("*", attribut) in self.politiques:
            return self.politiques[("*", attribut)]
        return PolitiqueVariante("*", attribut, "UNKNOWN", "UNKNOWN", False)


def charger_connaissance(version: str = "v1") -> Connaissance:
    base = DATASET_ROOT / version / "kg"
    politiques = {}
    for r in json.loads((base / "variant_policies.json").read_text(encoding="utf-8")):
        politiques[(r["canonical_code_pattern"], r["attribute_name"])] = PolitiqueVariante(
            motif_categorie=r["canonical_code_pattern"],
            attribut=r["attribute_name"],
            politique_valeur_differente=r["different_value_policy"] or r["policy"],
            politique_valeur_absente=r["missing_value_policy"] or "REVIEW_REQUIRED",
            groupe_prix_autorise=bool(r["price_group_allowed"]),
        )
    lexiques = json.loads((base / "lexiques.json").read_text(encoding="utf-8"))
    return Connaissance(
        politiques=politiques,
        jetons_risques=set(lexiques.get("tokens_variantes_risques", [])),
    )


def charger_specs(version: str = "v1") -> dict[int, dict]:
    """Champs normalisés, sortie gelée de l'étape 1 du pipeline."""
    chemin = DATASET_ROOT / version / "pipeline01_specs.jsonl"
    out = {}
    with chemin.open(encoding="utf-8") as f:
        for ligne in f:
            rec = json.loads(ligne)
            out[int(rec["offre_id"])] = rec["specs"]
    return out


# ══════════════════════════════════════════════════════════════════════════════
# Étape 2 — Blocking
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class OffreAppariable:
    id: int
    site_id: int
    code_categorie: str
    id_categorie: int
    cle_nom: str
    marque: str
    quantite: float
    unite: str
    type_produit: str | None
    product_kind: str | None
    attributs: dict


def cle_de_bloc(o: OffreAppariable) -> tuple:
    """Marque, quantité, unité. Deux offres qui ne partagent pas ce triplet ne
    seront jamais comparées."""
    return (o.marque, round(o.quantite, 4), o.unite)


def _arbre_categories(ds: Dataset):
    par_id = {
        int(c["id"]): {
            "id": int(c["id"]), "code": c["code"],
            "parent_id": int(c["parent_id"]) if c["parent_id"] not in ("", None) else None,
            "is_leaf": c["is_leaf"] in ("True", "true", "t", "1", True),
        }
        for c in ds.categories
    }
    ancetres = {}
    for cid in par_id:
        acc, courant = {cid}, par_id[cid]
        while courant and courant["parent_id"] is not None:
            acc.add(courant["parent_id"])
            courant = par_id.get(courant["parent_id"])
        ancetres[cid] = acc
    profondeur = {cid: len(ancetres[cid]) for cid in par_id}
    return par_id, ancetres, profondeur


def _ancetre_commun(a: int, b: int, par_id, ancetres) -> str | None:
    """Compatibles si même catégorie, ou si l'une est ancêtre de l'autre.
    Deux catégories sœurs ne le sont pas."""
    if a == b:
        return par_id[a]["code"]
    if a in ancetres.get(b, set()):
        return par_id[a]["code"]
    if b in ancetres.get(a, set()):
        return par_id[b]["code"]
    return None


def _appariable(ds: Dataset, specs: dict, offre, id_par_code) -> OffreAppariable | None:
    cle = specs.get("nom_matching_key") or specs.get("matching_key")
    marque = specs.get("marque_norm") or (offre.marque or "").lower()
    qte, unite = specs.get("quantite_canonique"), (specs.get("unite_canonique") or "").strip().lower()
    if not cle or not marque or qte in (None, "") or not unite:
        return None
    try:
        qte = float(str(qte).replace(",", "."))
    except (TypeError, ValueError):
        return None
    attributs = specs.get("attributs_canoniques")
    if not isinstance(attributs, dict):
        attributs = specs.get("attributs") or {}
    return OffreAppariable(
        id=offre.offre_id, site_id=offre.site_id,
        code_categorie=offre.canonical_category_code,
        id_categorie=id_par_code[offre.canonical_category_code],
        cle_nom=cle, marque=str(marque).strip().lower(),
        quantite=qte, unite=unite,
        type_produit=specs.get("type_produit") or None,
        product_kind=specs.get("product_kind") or None,
        attributs=dict(attributs),
    )


@dataclass
class Candidate:
    offre_a_id: int
    offre_b_id: int
    ancetre_commun: str
    code_a: str
    code_b: str
    force: str
    similarite: float
    jaccard: float
    inter_rayons: bool


def blocking(ds: Dataset, specs_par_id: dict, scope: str,
             seuil_nom: float = 0.50, inter_rayons: bool = True):
    """Génère les paires candidates d'un périmètre."""
    par_id, ancetres, profondeur = _arbre_categories(ds)
    id_par_code = {v["code"]: k for k, v in par_id.items()}

    noeud = next((v for v in par_id.values() if v["code"] == scope), None)
    if noeud is None:
        raise ValueError(f"périmètre inconnu : {scope}")
    ids_scope = {noeud["id"]}
    if noeud["is_leaf"] and noeud["parent_id"] is not None:
        ids_scope.add(noeud["parent_id"])          # le parent sert de contexte

    site_a, site_b = ds.sites
    appariables = {}
    for o in ds.offers:
        m = _appariable(ds, specs_par_id.get(o.offre_id, {}), o, id_par_code)
        if m:
            appariables[o.offre_id] = m

    offres_a = [m for m in appariables.values()
                if m.site_id == site_a and m.id_categorie in ids_scope]
    offres_b = [m for m in appariables.values() if m.site_id == site_b]
    if not inter_rayons:
        offres_b = [m for m in offres_b if m.id_categorie in ids_scope]

    blocs = defaultdict(list)
    for ob in offres_b:
        blocs[cle_de_bloc(ob)].append(ob)

    def dans_scope(code):
        return bool(code and (code == scope or code.startswith(scope + ".")))

    sortie, stats = [], Counter()
    for oa in offres_a:
        for ob in blocs.get(cle_de_bloc(oa), []):
            stats["compares"] += 1
            commun = _ancetre_commun(oa.id_categorie, ob.id_categorie, par_id, ancetres)
            croise, signal = False, None

            if not commun:
                meme_kind = bool(oa.product_kind and oa.product_kind == ob.product_kind)
                meme_type = bool(oa.type_produit and oa.type_produit == ob.type_produit)
                if not (inter_rayons and (meme_kind or meme_type)):
                    stats["rejetes_rayon"] += 1
                    continue
                croise, signal = True, ("product_kind" if meme_kind else "type_produit")
                partages = ancetres.get(oa.id_categorie, set()) & ancetres.get(ob.id_categorie, set())
                lca = max(partages, key=lambda c: profondeur.get(c, 0)) if partages else None
                commun = par_id[lca]["code"] if lca else "__inter_rayons__"
            elif not any((dans_scope(commun), dans_scope(oa.code_categorie), dans_scope(ob.code_categorie))):
                stats["rejetes_rayon"] += 1
                continue

            sim = similarite_nom(oa.cle_nom, ob.cle_nom)
            jac = jaccard(oa.cle_nom, ob.cle_nom)
            communs = len(jetons(oa.cle_nom) & jetons(ob.cle_nom))
            meme_type = bool(oa.type_produit and ob.type_produit and oa.type_produit == ob.type_produit)

            if croise:
                fort = signal == "product_kind"
                garder = (sim >= 0.70 or jac >= 0.62
                          or (fort and sim >= 0.55 and communs >= 2)
                          or (not fort and sim >= 0.62 and communs >= 2))
            else:
                garder = (sim >= 0.65 or jac >= 0.60
                          or (sim >= seuil_nom and communs >= 2)
                          or (meme_type and sim >= 0.45 and communs >= 2)
                          or (sim >= 0.95 and communs >= 1))

            if not garder:
                stats["rejetes_nom"] += 1
                continue

            stats["inter_rayons"] += int(croise)
            sortie.append(Candidate(
                offre_a_id=oa.id, offre_b_id=ob.id, ancetre_commun=commun,
                code_a=oa.code_categorie, code_b=ob.code_categorie,
                force=("INTER_RAYONS" if croise
                       else ("FORTE" if (sim >= 0.65 or jac >= 0.60) else "MOYENNE")),
                similarite=round(sim, 4), jaccard=round(jac, 4), inter_rayons=croise,
            ))

    stats["candidates"] = len(sortie)
    return sortie, dict(stats)


# ══════════════════════════════════════════════════════════════════════════════
# Étape 3 — Score et décision
# ══════════════════════════════════════════════════════════════════════════════

POIDS = {"nom": 0.35, "marque": 0.20, "quantite": 0.20,
         "categorie": 0.10, "attributs": 0.10, "type": 0.05}

_ATTRS_IGNORES = ("variant_signature", "price_impact_variant", "benefice_signature")


def _categorie_de_politique(commun, code_a, code_b) -> str | None:
    """Quand une paire relie une offre rangée sur un parent à une offre rangée
    sur la feuille, c'est la politique de la FEUILLE qui doit s'appliquer."""
    codes = list(dict.fromkeys(c for c in (code_a, code_b) if c))
    if len(codes) == 1:
        return codes[0]
    descendants = [c for c in codes if all(c == o or c.startswith(o + ".") for o in codes)]
    return descendants[0] if len(descendants) == 1 else (commun or (codes[0] if codes else None))


def _score_quantite(q1, u1, q2, u2) -> float:
    """Tolérance de 2 % : les arrondis d'affichage diffèrent d'un site à l'autre."""
    if q1 is None or q2 is None or not u1 or not u2 or u1 != u2:
        return 0.0
    return 1.0 if abs(q1 - q2) <= max(q1, q2) * 0.02 else 0.0


def _cle_residuelle(cle_a, cle_b, attrs_a, attrs_b, specs_a, specs_b) -> tuple[str, str]:
    """Retire des deux clés les mots déjà portés par un attribut SYMÉTRIQUE.

    Un titre détaillé face à un titre générique redevient comparable, sans
    ouvrir la porte aux faux appariements : un attribut présent d'un seul côté
    (fruit = abricot contre rien) n'est jamais retiré.
    """
    couverts = set()
    for k in set(attrs_a) & set(attrs_b):
        if k in _ATTRS_IGNORES:
            continue
        v = attrs_a.get(k)
        if v and str(v) == str(attrs_b.get(k)):
            couverts |= jetons(normaliser_texte(str(v).replace("_", " ").replace("-", " ")))
    for champ in ("product_kind", "product_family"):
        va, vb = specs_a.get(champ), specs_b.get(champ)
        if va and vb and va == vb:
            couverts |= jetons(normaliser_texte(str(va).replace("_", " ").replace("-", " ")))
    return (" ".join(t for t in (cle_a or "").split() if t not in couverts),
            " ".join(t for t in (cle_b or "").split() if t not in couverts))


def _comparer_attributs(conn: Connaissance, code_categorie, attrs_a, attrs_b):
    """Moteur de politiques : chaque attribut discordant est classé par la
    consigne métier du périmètre, pas par une heuristique générique."""
    veto, review, groupe_prix, details = [], [], [], []
    for cle in sorted(set(attrs_a) | set(attrs_b)):
        va, vb = attrs_a.get(cle) or "", attrs_b.get(cle) or ""
        if str(va) == str(vb):
            continue
        pol = conn.politique(code_categorie, cle)
        absente = va in ("", None, [], {}) or vb in ("", None, [], {})
        choisie = pol.politique_valeur_absente if absente else pol.politique_valeur_differente
        item = {"attribut": cle, "valeur_a": va, "valeur_b": vb, "politique": choisie,
                "contexte": "valeur_absente" if absente else "valeur_differente"}
        details.append(item)
        if choisie in {"HARD_MATCH", "PRICE_IMPACT"}:
            veto.append(item)
        elif choisie == "PRICE_NEUTRAL" and pol.groupe_prix_autorise:
            groupe_prix.append(item)
        else:
            review.append(item)
    return details, veto, review, groupe_prix


def _motif_product_kind(conn, code_categorie, specs_a, specs_b):
    """Deux types de produit différents = deux produits différents, quand la
    politique du périmètre le dit. Inerte sinon."""
    ka = (specs_a.get("product_kind") or "").strip()
    kb = (specs_b.get("product_kind") or "").strip()
    if not ka or not kb or ka == kb:
        return None
    pol = conn.politique(code_categorie, "product_kind")
    choisie = pol.politique_valeur_differente
    if choisie in (None, "", "UNKNOWN"):
        return None
    item = {"attribut": "product_kind", "valeur_a": ka, "valeur_b": kb,
            "politique": choisie, "contexte": "valeur_differente"}
    # Garde-fou : un type explicitement incertain ne provoque jamais un refus dur.
    faible = any(
        (s.get("type_confidence") is not None and float(s["type_confidence"]) < 0.80)
        for s in (specs_a, specs_b)
    )
    if choisie in ("HARD_MATCH", "PRICE_IMPACT") and faible:
        item["politique"] = "REVIEW_REQUIRED"
        return item, "REVIEW_REQUIRED"
    return item, choisie


def _asymetrie_jetons_risques(conn, nom_a, nom_b, attrs_a, attrs_b):
    """Un mot de variante présent dans un seul titre, et couvert par aucun
    attribut structuré, demande un avis humain."""
    def couverts(attrs):
        out = set()
        for k, v in (attrs or {}).items():
            if k in _ATTRS_IGNORES:
                continue
            out |= jetons(normaliser_texte(str(k).replace("_", " ")))
            if v:
                out |= jetons(normaliser_texte(str(v).replace("_", " ")))
        return out

    deja = couverts(attrs_a) | couverts(attrs_b)
    ja, jb = jetons(nom_a), jetons(nom_b)
    asymetriques = ((ja - jb) | (jb - ja)) & conn.jetons_risques - deja
    return [{"attribut": "jeton_brut", "valeur_a": t, "valeur_b": "",
             "politique": "REVIEW_REQUIRED", "contexte": "asymetrie_titre"}
            for t in sorted(asymetriques)]


def _decision(score_total, score_nom, n_veto, n_review, n_prix):
    """Cascade : les vetos d'abord, l'abstention ensuite, les seuils en dernier."""
    if n_veto > 0:
        return "NO_MATCH", "NO_MATCH", "NONE"
    if n_review > 0:
        return "REVIEW", "REVIEW", "NONE"
    if n_prix > 0:
        if score_total >= 0.70 and score_nom >= 0.25:
            return "REVIEW", "REVIEW_PRICE_GROUP", "PRICE_COMPARABLE_GROUP"
        return "NO_MATCH", "NO_MATCH", "NONE"
    if score_total >= 0.95 and score_nom >= 0.90:
        return "AUTO_MATCH", "AUTO_MATCH_STRICT", "STRICT_PRODUCT"
    if score_total >= 0.78:
        return "REVIEW", "REVIEW", "STRICT_PRODUCT"
    return "NO_MATCH", "NO_MATCH", "STRICT_PRODUCT"


def scorer(candidats, ds: Dataset, specs_par_id: dict, conn: Connaissance,
           memoire: dict | None = None) -> list[PairPrediction]:
    """Décide de chaque paire candidate."""
    predictions = []
    for c in candidats:
        sa = specs_par_id.get(c.offre_a_id, {})
        sb = specs_par_id.get(c.offre_b_id, {})
        oa, ob = ds.offer(c.offre_a_id), ds.offer(c.offre_b_id)

        attrs_a = sa.get("attributs_canoniques") if isinstance(sa.get("attributs_canoniques"), dict) else (sa.get("attributs") or {})
        attrs_b = sb.get("attributs_canoniques") if isinstance(sb.get("attributs_canoniques"), dict) else (sb.get("attributs") or {})

        cle_a = sa.get("nom_matching_key") or ""
        cle_b = sb.get("nom_matching_key") or ""
        score_nom = similarite_nom(cle_a, cle_b)
        ra, rb = _cle_residuelle(cle_a, cle_b, attrs_a, attrs_b, sa, sb)
        if ra and rb:
            score_nom = max(score_nom, similarite_nom(ra, rb))
        elif cle_a and cle_b and not ra and not rb:
            score_nom = max(score_nom, 1.0)

        ma = (sa.get("marque_norm") or oa.marque or "").strip().lower()
        mb = (sb.get("marque_norm") or ob.marque or "").strip().lower()
        score_marque = 1.0 if ma and mb and ma == mb else 0.0

        def _f(v):
            try:
                return float(str(v).replace(",", "."))
            except (TypeError, ValueError):
                return None

        score_qte = _score_quantite(
            _f(sa.get("quantite_canonique")), (sa.get("unite_canonique") or "").lower(),
            _f(sb.get("quantite_canonique")), (sb.get("unite_canonique") or "").lower(),
        )
        score_cat = 1.0 if c.code_a == c.code_b else 0.85

        ka, kb = sa.get("product_kind"), sb.get("product_kind")
        ta, tb = sa.get("type_produit"), sb.get("type_produit")
        if ka and kb and ka == kb:
            score_type = 1.0
        elif ta and tb and ta == tb:
            score_type = 1.0
        elif not ta or not tb:
            score_type = 0.6
        else:
            score_type = 0.3

        cat_pol = _categorie_de_politique(c.ancetre_commun, c.code_a, c.code_b)
        details, veto, review, groupe_prix = _comparer_attributs(conn, cat_pol, attrs_a, attrs_b)

        motif_kind = _motif_product_kind(conn, cat_pol, sa, sb)
        if motif_kind:
            item, choisie = motif_kind
            details.append(item)
            (veto if choisie in ("HARD_MATCH", "PRICE_IMPACT")
             else groupe_prix if choisie == "PRICE_NEUTRAL" else review).append(item)

        asym = _asymetrie_jetons_risques(conn, oa.nom, ob.nom, attrs_a, attrs_b)
        if asym:
            details.extend(asym)
            pol_brut = conn.politique(cat_pol, "raw_variant_tokens")
            if pol_brut.politique_valeur_differente == "PRICE_NEUTRAL" and pol_brut.groupe_prix_autorise:
                groupe_prix.extend(asym)
            else:
                review.extend(asym)

        if veto:
            score_attrs = 0.0
        elif review:
            score_attrs = 0.7
        elif groupe_prix:
            score_attrs = 0.9
        else:
            score_attrs = 1.0

        score_total = round(
            POIDS["nom"] * score_nom + POIDS["marque"] * score_marque
            + POIDS["quantite"] * score_qte + POIDS["categorie"] * score_cat
            + POIDS["attributs"] * score_attrs + POIDS["type"] * score_type, 4)

        status, decision, niveau = _decision(
            score_total, score_nom, len(veto), len(review), len(groupe_prix))

        cle = (min(c.offre_a_id, c.offre_b_id), max(c.offre_a_id, c.offre_b_id))
        souvenir = (memoire or {}).get(cle)
        if souvenir:
            relation, confiance = souvenir["relation_type"], float(souvenir["confidence"])
            if relation == "NOT_SAME_PRODUCT":
                status, decision, niveau = "NO_MATCH", "NO_MATCH", "NONE"
            elif relation == "SAME_PRODUCT" and confiance >= 0.95:
                status, decision, niveau = "AUTO_MATCH", "AUTO_MATCH_STRICT", "STRICT_PRODUCT"
            elif relation in ("PRICE_COMPARABLE_GROUP", "SAME_PRICE_GROUP") and confiance >= 0.90:
                status, decision, niveau = "REVIEW", "REVIEW_PRICE_GROUP", "PRICE_COMPARABLE_GROUP"

        etiquette = MATCH if status == "AUTO_MATCH" else (NON_MATCH if status == "NO_MATCH" else ABSTAIN)
        predictions.append(PairPrediction(
            offre_a_id=c.offre_a_id, offre_b_id=c.offre_b_id,
            label=etiquette, score=score_total,
            detail={
                "status": status, "decision": decision, "match_level": niveau,
                "score_nom_key": round(score_nom, 4), "score_marque": score_marque,
                "score_quantite": score_qte, "score_categorie": score_cat,
                "score_type_produit": score_type, "score_attributs": score_attrs,
                "n_veto": len(veto), "n_review": len(review), "n_groupe_prix": len(groupe_prix),
                "raison": (details[0]["attribut"] if details else None),
                "motifs": details,
            },
        ))
    return predictions


# ══════════════════════════════════════════════════════════════════════════════
# Étape 4 — Référentiels
# ══════════════════════════════════════════════════════════════════════════════

def _composantes(aretes):
    parent = {}

    def trouver(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in aretes:
        ra, rb = trouver(a), trouver(b)
        if ra != rb:
            parent[rb] = ra
    groupes = defaultdict(list)
    for x in parent:
        groupes[trouver(x)].append(x)
    return [sorted(v) for v in groupes.values() if len(v) >= 2]


def _decouper_une_par_site(ids, site_de, score_de):
    """Contrainte métier dure : au plus une offre par enseigne.

    Appariement glouton par score décroissant, sans jamais fusionner deux
    groupes déjà formés — c'est ce qui empêche la sur-fusion transitive.
    """
    if not ids or max(Counter(site_de[i] for i in ids).values(), default=0) <= 1:
        return [list(ids)]

    aretes = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if site_de[a] == site_de[b]:
                continue
            s = score_de.get((min(a, b), max(a, b)))
            if s is not None:
                aretes.append((s, a, b))
    aretes.sort(reverse=True)

    groupe_de, groupes = {}, []
    for _s, a, b in aretes:
        ga, gb = groupe_de.get(a), groupe_de.get(b)
        if ga is None and gb is None:
            groupes.append({a, b})
            groupe_de[a] = groupe_de[b] = len(groupes) - 1
        elif ga is not None and gb is None:
            g = groupes[ga]
            if site_de[b] not in {site_de[m] for m in g} and all(
                    (min(b, m), max(b, m)) in score_de for m in g):
                g.add(b)
                groupe_de[b] = ga
        elif gb is not None and ga is None:
            g = groupes[gb]
            if site_de[a] not in {site_de[m] for m in g} and all(
                    (min(a, m), max(a, m)) in score_de for m in g):
                g.add(a)
                groupe_de[a] = gb
    for oid in ids:
        if oid not in groupe_de:
            groupes.append({oid})
            groupe_de[oid] = len(groupes) - 1
    return [sorted(g) for g in groupes]


def referentiels(predictions, ds: Dataset) -> list[list[int]]:
    aretes = [(p.offre_a_id, p.offre_b_id) for p in predictions if p.label == MATCH]
    score_de = {p.key: (p.score or 0.0) for p in predictions if p.label == MATCH}
    site_de = {o.offre_id: o.site_id for o in ds.offers}

    sortie = []
    for comp in _composantes(aretes):
        for groupe in _decouper_une_par_site(comp, site_de, score_de):
            if len(groupe) >= 2:
                sortie.append(groupe)
    return sortie
