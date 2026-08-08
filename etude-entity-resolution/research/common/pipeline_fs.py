"""Pipeline 2 — Record linkage probabiliste (Fellegi & Sunter, 1969).

Deuxième famille de l'étude. Là où le pipeline 1 encode à la main ce qui
distingue deux produits, celui-ci **apprend statistiquement** le pouvoir
discriminant de chaque champ, sans qu'on lui dise rien du domaine.

Le modèle, tel que Fellegi et Sunter le posent :

  * chaque paire est résumée en un **vecteur de comparaison** γ — un niveau
    d'accord par champ, pas une distance continue ;
  * deux populations le génèrent : les vraies paires (M) et les fausses (U) ;
  * on estime `m_k(j) = P(γ_k = j | M)` et `u_k(j) = P(γ_k = j | U)` par
    espérance-maximisation, **sans aucune étiquette** ;
  * le poids d'appariement d'une paire est la log-vraisemblance du rapport
    `w = Σ_k log₂( m_k(γ_k) / u_k(γ_k) )` ;
  * deux seuils découpent l'axe des poids en trois : appariement, rejet, et
    **revue cléricale** au milieu. Cette troisième sortie est dans l'article
    d'origine — elle correspond exactement à l'abstention du pipeline 1.

Règle du jeu respectée ici : ce module ne lit que `offers.csv`. Aucune
connaissance métier, aucun `product_kind`, aucun champ produit par le
pipeline 1. Il fabrique lui-même ses champs, comme le ferait un ingénieur
découvrant le problème.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from research.common.dataset import Dataset, Offer
from research.common.evaluation import ABSTAIN, MATCH, NON_MATCH, PairPrediction

# ══════════════════════════════════════════════════════════════════════════════
# Normalisation générique — ce qu'un ingénieur écrit sans connaître le domaine
# ══════════════════════════════════════════════════════════════════════════════

_MOT = re.compile(r"[a-z0-9]+")
_BALISE = re.compile(r"<[^>]+>")

# Mots vides du commerce alimentaire francophone. Une liste d'arrêt générique,
# pas un référentiel métier : elle ne dit rien sur les produits.
_VIDES = {
    "de", "du", "des", "le", "la", "les", "un", "une", "au", "aux", "et", "en",
    "a", "l", "d", "pour", "avec", "sans", "par", "sur", "the", "of",
    "boite", "boites", "paquet", "pack", "lot", "bidon", "bouteille", "flacon",
    "sachet", "pot", "tube", "piece", "pieces", "unite", "unites",
}

# Familles d'unités et facteur de conversion vers l'unité de référence.
_UNITES = {
    "kg": ("masse", 1.0), "kgs": ("masse", 1.0), "kilo": ("masse", 1.0),
    "g": ("masse", 0.001), "gr": ("masse", 0.001), "gramme": ("masse", 0.001),
    "grammes": ("masse", 0.001), "mg": ("masse", 1e-6),
    "l": ("volume", 1.0), "litre": ("volume", 1.0), "litres": ("volume", 1.0),
    "cl": ("volume", 0.01), "ml": ("volume", 0.001), "dl": ("volume", 0.1),
}

_QTE = re.compile(
    r"(?<![\w,.])(\d+(?:[.,]\d+)?)\s*(kgs?|kilo|grammes?|gr?|mg|litres?|l|cl|ml|dl)(?![a-z])",
    re.IGNORECASE,
)
_LOT = re.compile(r"(\d+)\s*[x*]\s*(\d+(?:[.,]\d+)?)\s*([a-z]+)", re.IGNORECASE)


def _sans_accent(v: str) -> str:
    v = unicodedata.normalize("NFKD", str(v or "").lower())
    return "".join(c for c in v if not unicodedata.combining(c))


def texte_propre(v: str | None) -> str:
    return " ".join(_MOT.findall(_sans_accent(_BALISE.sub(" ", v or ""))))


def jetons_utiles(v: str | None) -> set[str]:
    return {t for t in texte_propre(v).split() if len(t) >= 2 and t not in _VIDES and not t.isdigit()}


def extraire_quantite(*sources: str | None) -> tuple[float | None, str | None, int | None]:
    """Quantité, famille d'unité, et taille de lot, lues dans le titre puis la
    description. Renvoie la quantité TOTALE, lot multiplié.

    Extraction purement lexicale : aucune règle par rayon, aucune inférence.
    """
    for src in sources:
        if not src:
            continue
        texte = _sans_accent(_BALISE.sub(" ", src))

        lot = _LOT.search(texte)
        if lot:
            n = int(lot.group(1))
            valeur = float(lot.group(2).replace(",", "."))
            unite = lot.group(3).lower()
            if unite in _UNITES:
                famille, facteur = _UNITES[unite]
                return round(valeur * facteur * n, 6), famille, n

        trouve = _QTE.search(texte)
        if trouve:
            valeur = float(trouve.group(1).replace(",", "."))
            unite = trouve.group(2).lower()
            if unite in _UNITES:
                famille, facteur = _UNITES[unite]
                # « lot de 3 » exprimé en toutes lettres avant la quantité
                mult = re.search(r"\b(?:lot|pack|paquet|les)\s+(?:de\s+)?(\d+)\b", texte)
                n = int(mult.group(1)) if mult and 2 <= int(mult.group(1)) <= 24 else None
                total = valeur * facteur * (n or 1)
                return round(total, 6), famille, n
    return None, None, None


def marque_normalisee(offre: Offer) -> str:
    """Marque canonique : nettoyage alphanumérique de ce que le site affiche.

    Pas de dictionnaire d'alias — le pipeline 2 n'a pas accès à celui du
    pipeline 1, et n'en construit pas.
    """
    brute = offre.marque_brute or offre.marque or ""
    return " ".join(texte_propre(brute).split())


@dataclass
class ChampsFS:
    """Ce que le pipeline 2 sait d'une offre, à partir du seul fichier brut."""
    offre_id: int
    site_id: int
    categorie: str
    marque: str
    jetons: set[str]
    titre: str
    quantite: float | None
    famille_unite: str | None
    lot: int | None
    prix: float | None


def extraire_champs(ds: Dataset) -> dict[int, ChampsFS]:
    out = {}
    for o in ds.offers:
        qte, famille, lot = extraire_quantite(o.nom, o.description)
        out[o.offre_id] = ChampsFS(
            offre_id=o.offre_id,
            site_id=o.site_id,
            categorie=o.canonical_category_code,
            marque=marque_normalisee(o),
            jetons=jetons_utiles(f"{o.nom} "),
            titre=texte_propre(o.nom),
            quantite=qte,
            famille_unite=famille,
            lot=lot,
            prix=o.prix_promotion or o.prix_original,
        )
    return out


# ══════════════════════════════════════════════════════════════════════════════
# Blocking multi-passes
# ══════════════════════════════════════════════════════════════════════════════

def _cles_de_bloc(c: ChampsFS, jetons_rares: set[str]) -> list[tuple]:
    """Trois passes indépendantes, dont on prend l'union.

    La pratique classique du record linkage : plusieurs clés imparfaites valent
    mieux qu'une clé parfaite, parce qu'une erreur sur un champ ne fait plus
    perdre la paire — les autres passes la rattrapent.
    """
    cles = []
    if c.marque:
        # Passe A — marque et contenance : précise, mais perd la paire dès qu'un
        # site exprime la quantité autrement.
        if c.quantite:
            cles.append(("marque_qte", c.marque, round(c.quantite, 4)))
        # Passe B — marque et un mot du titre en commun : rattrape la passe A
        # quand la quantité manque, sans ouvrir à toute la catégorie.
        for jeton in c.jetons:
            cles.append(("marque_jeton", c.marque, jeton))
    # Passe C — un mot rare partagé, sans la marque : dernier filet quand les
    # deux enseignes n'écrivent pas la marque de la même façon.
    for jeton in c.jetons & jetons_rares:
        cles.append(("jeton_rare", jeton))
    return cles


def blocking(ds: Dataset, champs: dict[int, ChampsFS], scope: str,
             seuil_rarete: int = 40) -> tuple[list[tuple[int, int]], dict]:
    """Paires candidates d'un périmètre, par union de trois passes."""
    site_a, site_b = ds.sites
    codes_scope = {o.canonical_category_code for o in ds.in_scope(scope)}
    parent = scope.rsplit(".", 1)[0] if "." in scope else None
    if parent:
        codes_scope.add(parent)

    dedans = [champs[o.offre_id] for o in ds.offers
              if o.canonical_category_code in codes_scope and o.offre_id in champs]
    a = [c for c in dedans if c.site_id == site_a]
    b = [c for c in dedans if c.site_id == site_b]

    # Un jeton est « rare » s'il apparaît peu : c'est lui qui discrimine.
    freq = Counter(j for c in dedans for j in c.jetons)
    rares = {j for j, n in freq.items() if n <= seuil_rarete}

    index = defaultdict(list)
    for cb in b:
        for cle in _cles_de_bloc(cb, rares):
            index[cle].append(cb.offre_id)

    paires, par_passe = set(), Counter()
    for ca in a:
        for cle in _cles_de_bloc(ca, rares):
            for oid in index.get(cle, ()):
                if (ca.offre_id, oid) not in paires:
                    par_passe[cle[0]] += 1
                paires.add((ca.offre_id, oid))

    return sorted(paires), {
        "offres_a": len(a), "offres_b": len(b),
        "jetons_rares": len(rares),
        "candidates": len(paires),
        "par_passe": dict(par_passe),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Vecteurs de comparaison
# ══════════════════════════════════════════════════════════════════════════════

def _sim_jaccard(ja: set, jb: set) -> float:
    if not ja and not jb:
        return 1.0
    if not ja or not jb:
        return 0.0
    return len(ja & jb) / len(ja | jb)


#: Les champs comparés, et leur nombre de niveaux d'accord. Fellegi-Sunter
#: admet des accords partiels : c'est ce qui lui permet de distinguer « proche »
#: de « identique ».
#:
#: Le choix des champs n'est pas libre. Le modèle suppose qu'ils sont
#: conditionnellement indépendants ; deux champs qui mesurent la même chose
#: comptent donc leur signal deux fois et déséquilibrent le poids total. C'est
#: pourquoi la similarité de titre n'apparaît qu'une fois — une première version
#: comptait aussi le nombre de mots communs, ce qui doublait son poids et
#: faisait converger l'estimation vers un amas de titres identiques portant des
#: marques différentes. De même, quantité et unité sont fusionnées en un seul
#: champ « contenance ».
CHAMPS_COMPARES = ("titre", "marque", "contenance", "categorie", "prix")

NIVEAUX = {"titre": 4, "marque": 3, "contenance": 4, "categorie": 3, "prix": 4}


def vecteur_comparaison(a: ChampsFS, b: ChampsFS) -> tuple[int, ...]:
    sim = _sim_jaccard(a.jetons, b.jetons)
    v_titre = 3 if sim >= 0.80 else 2 if sim >= 0.55 else 1 if sim >= 0.30 else 0

    if not a.marque or not b.marque:
        v_marque = 1
    else:
        v_marque = 2 if a.marque == b.marque else 0

    if a.quantite is None or b.quantite is None or not a.famille_unite or not b.famille_unite:
        v_contenance = 1                       # information manquante d'un côté
    elif a.famille_unite != b.famille_unite:
        v_contenance = 0                       # masse contre volume : incomparable
    else:
        ecart = abs(a.quantite - b.quantite) / max(a.quantite, b.quantite, 1e-9)
        v_contenance = 3 if ecart <= 0.02 else 2 if ecart <= 0.10 else 0

    if a.categorie == b.categorie:
        v_cat = 2
    elif a.categorie.startswith(b.categorie + ".") or b.categorie.startswith(a.categorie + "."):
        v_cat = 1
    else:
        v_cat = 0

    if a.prix is None or b.prix is None or max(a.prix, b.prix) <= 0:
        v_prix = 1
    else:
        ecart = abs(a.prix - b.prix) / max(a.prix, b.prix)
        v_prix = 3 if ecart <= 0.05 else 2 if ecart <= 0.20 else 1 if ecart <= 0.50 else 0

    return (v_titre, v_marque, v_contenance, v_cat, v_prix)


# ══════════════════════════════════════════════════════════════════════════════
# Estimation espérance-maximisation
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ModeleFS:
    """Paramètres du modèle : proportion de vraies paires, et pour chaque champ
    la loi de son niveau d'accord dans chacune des deux populations."""
    p: float
    m: list[list[float]]
    u: list[list[float]]
    iterations: int = 0
    log_vraisemblance: list[float] = field(default_factory=list)

    def poids(self, vecteur: tuple[int, ...]) -> float:
        """Poids d'appariement en bits — la somme des log-rapports de Fellegi-Sunter."""
        total = 0.0
        for k, niveau in enumerate(vecteur):
            total += math.log2(max(self.m[k][niveau], 1e-9) / max(self.u[k][niveau], 1e-9))
        return total

    def proba_match(self, vecteur: tuple[int, ...]) -> float:
        a = self.p
        b = 1 - self.p
        for k, niveau in enumerate(vecteur):
            a *= max(self.m[k][niveau], 1e-9)
            b *= max(self.u[k][niveau], 1e-9)
        return a / (a + b) if (a + b) > 0 else 0.0


def ajuster_em(vecteurs: list[tuple[int, ...]], iterations: int = 300,
               tolerance: float = 1e-8, p_initial: float = 0.02,
               p_max: float | None = None) -> ModeleFS:
    """Estime m, u et p sans aucune étiquette.

    Hypothèse de Fellegi-Sunter : les champs sont **conditionnellement
    indépendants** dans chaque population. Elle est fausse ici — la quantité et
    l'unité sont liées, le titre et les jetons communs aussi — et le notebook en
    discute les conséquences. C'est l'hypothèse historique du modèle, on la
    garde pour rester fidèle à la méthode.

    L'initialisation compte plus qu'on ne croit. EM ne sait pas *laquelle* de ses
    deux composantes est la population des vraies paires ; mal amorcé, il
    converge vers un optimum local où la moitié des candidates sont déclarées
    vraies. On l'amorce donc sur ce que la structure du problème impose :

      * `u` part des fréquences observées — les fausses paires écrasent le
        candidat, les marginales sont donc une bonne approximation de `u` ;
      * `m` part concentré sur le niveau d'accord le plus élevé de chaque champ ;
      * `p` part petit : quelques pour cent des candidates seulement sont vraies.

    `p_max` borne la proportion de vraies paires. Ce n'est pas un réglage sur
    les étiquettes mais une **contrainte structurelle** : une offre d'une
    enseigne correspond au plus à une offre de l'autre, donc le nombre de vraies
    paires ne peut pas dépasser `min(|A|, |B|)`. Sans cette borne, EM absorbe
    volontiers un cinquième des candidates dans la population M.
    """
    n = len(vecteurs)
    tailles = [NIVEAUX[c] for c in CHAMPS_COMPARES]

    # u ← fréquences marginales observées
    u = []
    for k, t in enumerate(tailles):
        compte = [1e-3] * t
        for v in vecteurs:
            compte[v[k]] += 1
        total = sum(compte)
        u.append([x / total for x in compte])

    # m ← masse concentrée sur l'accord fort
    m = []
    for t in tailles:
        loi = [0.05 / max(t - 1, 1)] * t
        loi[t - 1] = 0.95
        m.append([x / sum(loi) for x in loi])

    p = p_initial
    historique = []
    g = [0.0] * n

    for tour in range(iterations):
        # ── E : probabilité que chaque paire vienne de la population M ────────
        ll = 0.0
        for i, v in enumerate(vecteurs):
            a, b = p, 1 - p
            for k, niveau in enumerate(v):
                a *= m[k][niveau]
                b *= u[k][niveau]
            total = a + b
            g[i] = a / total if total > 0 else 0.0
            ll += math.log(max(total, 1e-300))
        historique.append(ll)

        # ── M : réestimation des paramètres, pondérée par l'appartenance ──────
        somme_g = sum(g)
        somme_ng = n - somme_g
        for k, t in enumerate(tailles):
            num_m = [1e-6] * t
            num_u = [1e-6] * t
            for i, v in enumerate(vecteurs):
                num_m[v[k]] += g[i]
                num_u[v[k]] += 1 - g[i]
            m[k] = [x / (somme_g + t * 1e-6) for x in num_m]
            u[k] = [x / (somme_ng + t * 1e-6) for x in num_u]
        p = min(max(somme_g / n, 1e-6), p_max if p_max is not None else 0.5)

        if tour > 0 and abs(historique[-1] - historique[-2]) < tolerance * abs(historique[-2]):
            break

    return ModeleFS(p=p, m=m, u=u, iterations=len(historique), log_vraisemblance=historique)


def ajuster_supervise(vecteurs_annotes: list[tuple[int, ...]], etiquettes: list[bool],
                      population: list[tuple[int, ...]], p: float,
                      lissage: float = 1.0) -> ModeleFS:
    """Modèle hybride : `m` appris sur les annotations, `u` sur la population.

    C'est le régime « généralisation ». Trois précautions, sans lesquelles ce
    modèle donne n'importe quoi — et les trois sont instructives.

    **`u` ne peut pas s'apprendre sur les négatifs annotés.** Ces négatifs ne
    sont pas des paires au hasard : ce sont celles que le pipeline 1 avait jugées
    assez plausibles pour les proposer, donc des paires qui s'accordent déjà sur
    la marque et la contenance. Leur loi n'est pas celle des fausses paires en
    général. On estime donc `u` sur l'ensemble des candidates : les fausses
    paires y sont si majoritaires que les fréquences observées en sont une bonne
    approximation. C'est la pratique courante en record linkage.

    **`p` doit venir d'ailleurs.** Les paires annotées sont enrichies en vraies
    paires — un humain annote ce qui est douteux, pas au hasard. On reprend donc
    la valeur estimée sans étiquettes.

    **Un lissage de Laplace est indispensable.** Avec quelques centaines
    d'exemples, plusieurs niveaux d'accord ne sont jamais observés dans la
    population M ; une probabilité nulle produirait un poids infiniment négatif
    qui écraserait tous les autres champs.
    """
    tailles = [NIVEAUX[c] for c in CHAMPS_COMPARES]

    m = [[lissage] * t for t in tailles]
    n_m = 0
    for v, positif in zip(vecteurs_annotes, etiquettes):
        if not positif:
            continue
        n_m += 1
        for k, niveau in enumerate(v):
            m[k][niveau] += 1
    for k, t in enumerate(tailles):
        m[k] = [x / (n_m + t * lissage) for x in m[k]]

    u = []
    for k, t in enumerate(tailles):
        compte = [lissage] * t
        for v in population:
            compte[v[k]] += 1
        total = sum(compte)
        u.append([x / total for x in compte])

    return ModeleFS(p=p, m=m, u=u, iterations=0)


# ══════════════════════════════════════════════════════════════════════════════
# Seuils et décision
# ══════════════════════════════════════════════════════════════════════════════

def seuils_par_taux_erreur(modele: ModeleFS, vecteurs: list[tuple[int, ...]],
                           mu: float = 0.01, lam: float = 0.01) -> tuple[float, float]:
    """Les deux seuils de Fellegi-Sunter, dérivés du MODÈLE, pas des étiquettes.

    `mu` borne la proportion de fausses paires acceptées parmi les appariements
    déclarés ; `lam` borne la proportion de vraies paires perdues parmi les
    rejets. Aucune étiquette n'intervient — c'est ce qui rend le régime à froid
    honnête.
    """
    notes = sorted(
        ((modele.poids(v), modele.proba_match(v)) for v in vecteurs),
        key=lambda x: -x[0],
    )
    if not notes:
        return 0.0, 0.0

    # Seuil haut : on descend l'axe des poids tant que la proportion attendue de
    # fausses paires parmi les appariements déclarés reste sous mu.
    haut, faux = notes[0][0], 0.0
    for i, (poids, proba) in enumerate(notes, start=1):
        faux += 1 - proba
        if faux / i > mu:
            break
        haut = poids

    # Seuil bas : on remonte depuis le bas tant que la proportion attendue de
    # vraies paires sacrifiées reste sous lam.
    total_vrais = sum(p for _, p in notes) or 1e-9
    bas, perdus = notes[-1][0], 0.0
    for poids, proba in reversed(notes):
        perdus += proba
        if perdus / total_vrais > lam:
            break
        bas = poids

    # Un modèle très sûr de lui peut faire se croiser les deux seuils : il n'y a
    # alors plus de bande de revue, ce qui contredit le principe. On rouvre une
    # bande minimale autour du point de bascule.
    if bas >= haut:
        milieu = (bas + haut) / 2
        ecart = max(abs(milieu) * 0.02, 1.0)
        haut, bas = milieu + ecart, milieu - ecart
    return haut, bas


def seuils_par_etiquettes(modele: ModeleFS, vecteurs: list[tuple[int, ...]],
                          cles: list[tuple[int, int]],
                          etiquettes: dict[tuple[int, int], bool],
                          lam: float = 0.05) -> tuple[float, float]:
    """Seuils choisis sur les seules paires d'APPRENTISSAGE.

    Régime supervisé : le seuil haut maximise le F1 sur l'apprentissage, le seuil
    bas est le quantile `lam` des poids des vraies paires connues — en dessous,
    on rejette sans revue puisqu'aucune vraie paire n'y descend presque jamais.

    Les paires de test n'interviennent nulle part : c'est ce qui autorise à lire
    le résultat sur le test comme une mesure de généralisation.
    """
    annotees = [
        (modele.poids(v), etiquettes[(min(k), max(k))])
        for v, k in zip(vecteurs, cles)
        if (min(k), max(k)) in etiquettes
    ]
    if not annotees:
        return seuils_par_taux_erreur(modele, vecteurs)

    annotees.sort(key=lambda x: -x[0])
    total_pos = sum(1 for _, positif in annotees if positif) or 1
    tp = fp = 0
    meilleur, haut = -1.0, annotees[0][0]
    for poids, positif in annotees:
        tp += positif
        fp += not positif
        precision = tp / (tp + fp)
        rappel = tp / total_pos
        f1 = 2 * precision * rappel / (precision + rappel) if (precision + rappel) else 0.0
        if f1 > meilleur:
            meilleur, haut = f1, poids

    poids_positifs = sorted(p for p, positif in annotees if positif)
    if poids_positifs:
        index = max(0, int(lam * len(poids_positifs)) - 1)
        bas = poids_positifs[index]
    else:
        bas = haut
    if bas >= haut:
        bas = haut - 1.0
    return haut, bas


def decider(paires, champs: dict[int, ChampsFS], modele: ModeleFS,
            seuil_haut: float, seuil_bas: float) -> list[PairPrediction]:
    """Trois sorties, comme dans l'article de 1969 : appariement, rejet, et
    revue cléricale entre les deux."""
    predictions = []
    for a_id, b_id in paires:
        v = vecteur_comparaison(champs[a_id], champs[b_id])
        w = modele.poids(v)
        if w >= seuil_haut:
            etiquette, decision = MATCH, "LIEN"
        elif w <= seuil_bas:
            etiquette, decision = NON_MATCH, "NON_LIEN"
        else:
            etiquette, decision = ABSTAIN, "REVUE_CLERICALE"
        predictions.append(PairPrediction(
            offre_a_id=a_id, offre_b_id=b_id, label=etiquette, score=round(w, 4),
            detail={
                "status": {"LIEN": "AUTO_MATCH", "NON_LIEN": "NO_MATCH"}.get(decision, "REVIEW"),
                "decision": decision,
                "match_level": "STRICT_PRODUCT" if decision == "LIEN" else "NONE",
                "poids": round(w, 4),
                "proba_match": round(modele.proba_match(v), 4),
                "vecteur": dict(zip(CHAMPS_COMPARES, v)),
                "raison": None,
            },
        ))
    return predictions


def poids_par_champ(modele: ModeleFS) -> list[dict]:
    """Poids d'accord et de désaccord par champ — le tableau qui montre ce que
    le modèle a appris tout seul du pouvoir discriminant de chaque champ."""
    lignes = []
    for k, champ in enumerate(CHAMPS_COMPARES):
        for niveau in range(NIVEAUX[champ]):
            lignes.append({
                "champ": champ,
                "niveau": niveau,
                "m": round(modele.m[k][niveau], 4),
                "u": round(modele.u[k][niveau], 4),
                "poids_bits": round(math.log2(max(modele.m[k][niveau], 1e-9)
                                              / max(modele.u[k][niveau], 1e-9)), 3),
            })
    return lignes
