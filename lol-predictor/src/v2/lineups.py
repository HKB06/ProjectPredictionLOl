"""Effectif du jour : le cinq attendu d'une équipe avant un match.

Sans cela, le pronostic d'avant-match prend le dernier cinq ALIGNÉ : après un transfert, il
continue de compter le joueur parti (et d'ignorer l'arrivant) jusqu'au premier match joué.
Ici, le dernier cinq est corrigé par l'effectif suivi (`src.ingest.rosters`, relevé toutes les
6 h sur Leaguepedia) :

  - à un poste où l'équipe a inscrit quelqu'un à son prochain tournoi (`registered.csv`),
    l'inscription décide : le titulaire sortant reste s'il est inscrit, sinon le premier
    inscrit (ordre du wiki) prend sa place. C'est ce qui tranche quand l'effectif compte
    plusieurs joueurs au même poste (remplaçant, académie, recrue) ;
  - sans inscription à ce poste : un joueur du dernier cinq toujours à l'effectif reste en
    place, un joueur parti est remplacé par le joueur de l'effectif à ce poste ;
  - s'il est parti sans remplaçant connu, le poste est tenu par un joueur « inconnu », noté
    au niveau moyen de la ligue : on ne garde pas le niveau de celui qui est parti.

Un arrivant déjà vu en compétition garde sa note, son pool de champions et ses face-à-face :
le lien entre sa fiche Leaguepedia et son identifiant Oracle est appris sur les effectifs par
tournoi des saisons passées (même équipe, même tournoi, même pseudo).

Limites : l'effectif Leaguepedia ne dit pas qui est remplaçant (ses colonnes « remplaçant »
et « stagiaire » sont vides) ; une inscription incomplète avant la saison peut écarter un
titulaire dont la prolongation n'est pas encore annoncée (le changement est alors affiché :
« non inscrit au … »). Ce module ne peut pas être rejoué sur le passé (les effectifs ne sont
relevés que depuis novembre 2026) ; seule la règle d'inscription a été mesurée, sur 2025-2026
(cf. `rosters.registered`).
"""
from __future__ import annotations

import datetime as dt
from collections import defaultdict

import pandas as pd

from src.ingest import leaguepedia as lp
from src.ingest.load_oracle import load_config, read_seasons
from src.ingest.team_names import linked_names
from src.update.watchlist import norm
from src.v2.external import link_games

ROLES = ["top", "jng", "mid", "bot", "sup"]
ROSTER_ROLE = {"top": "top", "jungle": "jng", "mid": "mid", "bot": "bot", "support": "sup"}
UNKNOWN = "?:"                     # préfixe d'un poste dont le titulaire est inconnu
NEW = "lp:"                        # préfixe d'un joueur jamais vu en compétition

_roster_cache: dict = {}


def _page_id(page: str) -> str:
    return str(page).split(" (")[0]


def build_index(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    """Lien fiche Leaguepedia -> identifiant Oracle, et noms Leaguepedia de chaque équipe.

    `df` : jeu de données v2 (gameid, date, blue, red, yb)."""
    cfg = cfg or load_config()
    raw = read_seasons(cfg, {"gameid", "position", "playerid", "playername", "teamname"})
    raw = raw[raw["position"].astype(str).str.lower().isin(ROLES)]
    raw = raw.assign(pid=raw["playerid"].fillna(raw["playername"])).dropna(subset=["pid", "teamname"])
    by_game: dict = defaultdict(lambda: defaultdict(list))
    for gid, team, pid, name in zip(raw["gameid"], raw["teamname"], raw["pid"], raw["playername"]):
        by_game[gid][team].append((pid, name))

    page_pid: dict[str, str] = {}
    team_lp: dict[str, set] = defaultdict(set)
    # deux dernières saisons : un joueur absent depuis plus longtemps est traité en inconnu
    years = [int(y) for y in sorted(df["date"].dt.year.unique()) if lp.available(int(y))][-2:]
    for y in years:
        part = df[df["date"].dt.year == y].sort_values("date")
        link = link_games(part, y).dropna(subset=["page"])
        linked = {g: (p, a, b) for g, p, a, b in zip(link["gameid"], link["page"],
                                                     link["lp_blue"], link["lp_red"])}
        ros = lp.load("rosters", y).dropna(subset=["Player", "Team"])
        roster: dict[tuple, dict] = defaultdict(dict)
        for page, team, player in zip(ros["OverviewPage"], ros["Team"], ros["Player"]):
            roster[(page, team)].setdefault(norm(_page_id(player)), []).append(player)
        for g in part.itertuples():
            if g.gameid not in linked:
                continue
            page, lp_blue, lp_red = linked[g.gameid]
            for team, lp_team in ((g.blue, lp_blue), (g.red, lp_red)):
                if not isinstance(lp_team, str):
                    continue
                team_lp[team].add(lp_team)
                cands = roster.get((page, lp_team), {})
                for pid, name in by_game.get(g.gameid, {}).get(team, ()):
                    hit = cands.get(norm(name), [])
                    if len(hit) == 1:                      # un seul joueur de ce pseudo dans l'équipe
                        page_pid[hit[0]] = pid
    names = dict(zip(raw["pid"], raw["playername"]))
    # pseudo -> identifiants Oracle des deux dernières saisons (secours quand la fiche
    # Leaguepedia n'a pas pu être reliée : accepté seulement si le pseudo est unique)
    recent = raw[raw["season"] >= raw["season"].max() - 1]
    by_name: dict[str, set] = defaultdict(set)
    for pid, name in zip(recent["pid"], recent["playername"]):
        by_name[norm(name)].add(pid)
    return {"page_pid": page_pid, "team_lp": {t: sorted(v) for t, v in team_lp.items()},
            "names": names, "by_name": {k: sorted(v) for k, v in by_name.items()}}


def _roster() -> pd.DataFrame:
    """Effectifs actuels, relus seulement quand le fichier change."""
    from src.ingest import rosters as ro
    path = ro.DIR / "current.csv" if hasattr(ro, "DIR") else None
    key = path.stat().st_mtime if path is not None and path.exists() else None
    if _roster_cache.get("key") != key or "df" not in _roster_cache:
        try:
            cur = ro.read("current.csv")
        except Exception:
            cur = pd.DataFrame(columns=["player", "id", "team", "role", "sub"])
        if len(cur):
            cur = cur.assign(tkey=cur["team"].map(norm),
                             pos=cur["role"].astype(str).str.strip().str.lower().map(ROSTER_ROLE))
        _roster_cache.update(key=key, df=cur)
    return _roster_cache["df"]


def _registered() -> pd.DataFrame:
    """Inscrits aux tournois à venir ou en cours (`rosters.registered`), relus quand le
    fichier change. Vide tant que le relevé n'a pas tourné : on retombe sur l'effectif seul."""
    from src.ingest import rosters as ro
    path = ro.DIR / "registered.csv"
    key = path.stat().st_mtime if path.exists() else None
    if _roster_cache.get("reg_key") != key or "reg" not in _roster_cache:
        try:
            reg = ro.read("registered.csv")
        except Exception:
            reg = pd.DataFrame()
        if len(reg):
            reg = reg.assign(tkey=reg["team"].map(norm),
                             pos=reg["role"].astype(str).str.strip().str.lower().map(ROSTER_ROLE),
                             when=pd.to_datetime(reg["start"], errors="coerce"))
        _roster_cache.update(reg_key=key, reg=reg)
    return _roster_cache["reg"]


def _next_tournament(keys: set, today: dt.date | None = None) -> tuple[pd.DataFrame, str | None]:
    """Inscrits de l'équipe à son tournoi du moment, dans l'ordre du wiki : le dernier
    tournoi commencé et pas fini ; à défaut le prochain (un tournoi pas encore daté passe en
    dernier). Le début d'un tournoi efface donc le précédent, même si le wiki n'a pas noté
    sa fin."""
    from src.ingest import rosters as ro
    reg = _registered()
    if not len(reg):
        return reg, None
    mine = ro.open_tournaments(reg[reg["tkey"].isin(keys)], today)
    if mine.empty:
        return mine, None
    started = mine[mine["when"] <= pd.Timestamp(today or dt.date.today())]
    if len(started):
        first = started.sort_values(["when", "tournament"])["tournament"].iloc[-1]
    else:
        first = mine.sort_values(["when", "tournament"], na_position="last")["tournament"].iloc[0]
    return mine[mine["tournament"] == first].sort_values("n"), str(first)


def expected(index: dict | None, team: str, last: dict) -> dict:
    """Le cinq attendu de `team`. `last` : {poste: identifiant} du dernier cinq aligné.

    Deux sources, relevées sur Leaguepedia : l'effectif actuel de l'équipe, et les joueurs
    qu'elle a inscrits à son prochain tournoi. À un poste où elle a inscrit quelqu'un,
    l'inscription décide (le titulaire sortant reste s'il est inscrit, sinon le premier
    inscrit prend sa place) ; aux autres postes, l'effectif décide.

    Renvoie {"lineup": {poste: identifiant}, "changes": [texte], "names": {identifiant: pseudo},
    "known": l'équipe a-t-elle un effectif suivi ?}."""
    out = {"lineup": dict(last), "changes": [], "names": {}, "known": False, "pages": {}}
    if not index:
        return out
    cur = _roster()
    # noms sous lesquels le wiki peut connaître l'équipe : le sien, ceux de ses games reliées,
    # et ses noms successifs (équipe renommée qui n'a pas encore rejoué)
    keys = {norm(team)} | {norm(t) for t in index["team_lp"].get(team, ())} | linked_names(team)
    rows = cur[cur["tkey"].isin(keys)] if len(cur) else cur
    regs, tournament = _next_tournament(keys)
    if not len(rows) and not len(regs):
        return out
    out["known"] = True
    pid_of, names = {}, index["names"]
    last_by_name = {norm(names.get(p, p)): p for p in last.values()}

    def resolve(page, pseudo) -> str:
        pid = index["page_pid"].get(page)
        if pid is None:                    # fiche non reliée : même pseudo que le dernier cinq,
            key = norm(pseudo)             # sinon pseudo unique en compétition, sinon inconnu
            same = index.get("by_name", {}).get(key, [])
            pid = last_by_name.get(key) or (same[0] if len(same) == 1 else NEW + str(page))
        return pid

    at_role: dict[str, list] = defaultdict(list)
    by_key: dict[str, str] = {}            # pseudo normalisé -> fiche de l'effectif
    if len(rows):
        for page, pid_name, pos in zip(rows["player"], rows["id"], rows["pos"]):
            pid = pid_of[page] = resolve(page, pid_name)
            out["names"][pid] = names.get(pid, str(pid_name))
            by_key.setdefault(norm(_page_id(page)), page)
            by_key.setdefault(norm(pid_name), page)
            if isinstance(pos, str):
                at_role[pos].append(pid)
    # Inscrits au prochain tournoi : le wiki n'écrit pas toujours le joueur comme sa fiche
    # (« lingyo » / « Lingyo ») ; on le rattache à l'effectif par le pseudo.
    enrolled: dict[str, list] = defaultdict(list)
    if len(regs):
        for page, pos in zip(regs["player"], regs["pos"]):
            if not isinstance(pos, str):
                continue
            mine = page if page in pid_of else by_key.get(norm(_page_id(page)))
            if mine is not None:
                pid = pid_of[mine]
            else:
                pid = pid_of[page] = resolve(page, _page_id(page))
                out["names"][pid] = names.get(pid, _page_id(page))
            if pid not in enrolled[pos]:
                enrolled[pos].append(pid)
    here = set(pid_of.values())
    # 1) qui reste à son poste : inscrit à ce poste, ou, sans inscription, encore à l'effectif
    kept = {role: p for role, p in last.items()
            if (p in enrolled[role]) or (not enrolled[role] and p in here)}
    used = set(kept.values())
    # 2) les autres postes : premier inscrit libre, sinon premier joueur libre de l'effectif
    for role in ROLES:
        old = last.get(role)
        if role in kept:
            continue
        by_reg = bool(enrolled[role])
        free = [p for p in (enrolled[role] if by_reg else at_role.get(role, [])) if p not in used]
        old_name = names.get(old, old) if old else "personne"
        if free:
            new = free[0]
            used.add(new)
            out["lineup"][role] = new
            more = f" (ou {', '.join(out['names'][p] for p in free[1:])})" if len(free) > 1 else ""
            why = f", non inscrit au {tournament}" if by_reg and old in here else ""
            out["changes"].append(f"{role} : {out['names'][new]} remplace {old_name}{why}{more}")
        elif old in here:                  # inscrits déjà placés ailleurs : le sortant reste
            used.add(old)
        elif old:
            ghost = f"{UNKNOWN}{team}:{role}"
            out["lineup"][role] = ghost
            out["names"][ghost] = "inconnu"
            out["changes"].append(f"{role} : {old_name} a quitté l'équipe, remplaçant inconnu")
    page_of = {pid: page for page, pid in pid_of.items()}
    out["pages"] = {role: page_of[pid] for role, pid in out["lineup"].items() if pid in page_of}
    return out
