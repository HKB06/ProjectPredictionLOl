"""Noms successifs d'une même équipe : « Vivo Keyd Stars » devenu « Keyd Stars », « RED
Canids » affiché « RED Kalunga » par lolesports.

Sert à RECONNAÎTRE une équipe du calendrier ou de Polymarket écrite sous un autre de ses noms
que celui des données (`src.update.watchlist.alias_of`, `same_team`).

Ne sert PAS à recoller l'historique d'une équipe renommée dans le modèle. Testé le
02/01/2027 (walk-forward 2023-2026, 27 équipes reliées) : gain nul sur l'ensemble
(+0,08 millième de log-loss, +0,07 [-0,04 ; +0,17] sur les ligues pariables) et perte sur les
15 premières games sous le nouveau nom (-7,6 [-13,7 ; -1,6], 300 games). Un changement de nom
va souvent avec un changement d'effectif : repartir d'une note d'équipe neuve, avec les notes
des joueurs qui suivent chacun, prévoit mieux que garder l'ancienne note d'équipe.

Source : table `TeamRenames` de Leaguepedia, relevée avec les effectifs (`renames.csv`, source
`rosters`), complétée ici par les noms de sponsor que le wiki ne note pas.
"""
from __future__ import annotations

import re
import unicodedata

import pandas as pd

from src.ingest.load_oracle import ROOT

RENAMES = ROOT / "data" / "external" / "rosters" / "renames.csv"
RENAME_VERBS = {"rename", "rebrand", "reband"}      # pas « acquire » : une autre structure
# (ancien nom, nouveau nom) absents du wiki.
MANUAL_RENAMES = [("RED Canids", "RED Kalunga"),
                  ("KaBuM! Ilha das Lendas", "KaBuM! Esports")]
_graph: dict = {}


def name_key(name) -> str:
    """Nom d'équipe comparable : sans la précision entre parenthèses du wiki (« Rogue
    (European Team) »), sans accents, casse ni ponctuation."""
    s = re.sub(r"\s*\([^)]*\)\s*$", "", str(name))
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s.lower() if c.isalnum())


def renames_version() -> float:
    try:
        return RENAMES.stat().st_mtime
    except OSError:
        return 0.0


def rename_links() -> list[tuple[str, str]]:
    """(ancien nom, nouveau nom) : relevé Leaguepedia puis compléments manuels."""
    links: list[tuple[str, str]] = []
    try:
        r = pd.read_csv(RENAMES, dtype=str, keep_default_na=False)
        r = r[r["verb"].str.lower().isin(RENAME_VERBS)]
        links = [(o, n) for o, n in zip(r["old"], r["new"]) if o and n]
    except (OSError, ValueError, KeyError):
        pass                                       # pas encore de relevé : compléments seuls
    return links + MANUAL_RENAMES


def _neighbours() -> dict[str, set]:
    """Clé de nom -> clés des noms qui l'ont précédé ou suivi. Gardé en mémoire tant que le
    relevé ne change pas."""
    ver = renames_version()
    if _graph.get("ver") != ver:
        both: dict[str, set] = {}
        for old, new in rename_links():
            a, b = name_key(old), name_key(new)
            if a and b and a != b:
                both.setdefault(a, set()).add(b)
                both.setdefault(b, set()).add(a)
        _graph.update(ver=ver, both=both)
    return _graph["both"]


def linked_names(name: str) -> set[str]:
    """Clés (`name_key`) de tous les noms portés par la même équipe, celle de `name` comprise."""
    both = _neighbours()
    seen, todo = set(), [name_key(name)]
    while todo:
        k = todo.pop()
        if k not in seen:
            seen.add(k)
            todo += both.get(k, ())
    return seen
