"""Contrôle d'installation du paquet autonome.

    python verifier_installation.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

echecs = []


def verifier(intitule, fonction):
    try:
        detail = fonction()
        print(f"  OK    {intitule}" + (f" — {detail}" if detail else ""))
    except Exception as exc:
        print(f"  ECHEC {intitule} — {type(exc).__name__}: {exc}")
        echecs.append(intitule)


print("Controle du paquet\n")

verifier("Python >= 3.10", lambda: (
    f"{sys.version_info.major}.{sys.version_info.minor}"
    if sys.version_info >= (3, 10) else 1 / 0
))


def _deps():
    import matplotlib, pandas               # noqa: F401
    return f"pandas {pandas.__version__}"


verifier("dependances installees", _deps)


def _dataset():
    from research.common.dataset import load_dataset
    ds = load_dataset("v1")
    return f"{len(ds.offers)} offres, {len(ds.gold)} paires annotees"


verifier("jeu de donnees lisible", _dataset)


def _gelees():
    from research.common.dataset import load_pipeline01_predictions
    p = load_pipeline01_predictions("v1", regime="froid")
    return f"{len(p)} decisions gelees du systeme"


verifier("sorties gelees lisibles", _gelees)


def _reference():
    from research.common.dataset import (
        load_dataset, load_pipeline01_predictions, load_pipeline01_specs,
    )
    from research.common import reference_impl as ref
    from research.common.evaluation import pairwise_report

    ds = load_dataset("v1")
    specs = load_pipeline01_specs("v1")
    conn = ref.charger_connaissance("v1")

    scope = ds.scopes[0]
    cands, _ = ref.blocking(ds, specs, scope)
    preds = ref.scorer(cands, ds, specs, conn, memoire=None)
    rapport = pairwise_report(preds, ds, scope)

    gelees = {(f.offre_a_id, f.offre_b_id) for f in load_pipeline01_predictions("v1")
              if f.scope == scope}
    mienne = {(c.offre_a_id, c.offre_b_id) for c in cands}
    return (f"{scope.split('.')[-1]} : {len(cands)} candidates, "
            f"blocking identique au systeme = {mienne == gelees}, "
            f"F1 decisif {rapport['decisif']['f1']}")


verifier("implementation de reference", _reference)

print()
if echecs:
    print(f"{len(echecs)} controle(s) en echec : " + ", ".join(echecs))
    sys.exit(1)
print("Tout est pret. Ouvrir research/notebooks/ et choisir le noyau << Etude ER >>.")
