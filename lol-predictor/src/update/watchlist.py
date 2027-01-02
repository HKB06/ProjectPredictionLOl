"""Watchlist pré-match : pour chaque match à venir, calcule NOTRE proba (Elo) à l'avance.

But (cf. SUIVI_PARIS, leçon n°1) : le goulot n'est plus le modèle mais le TIMING de la
mise. On calcule donc le penchant Elo des matchs des prochains jours, AVANT qu'ils
commencent, pour pouvoir poser le pari tôt (quand le marché soft est ouvert) si le book
sur-cote un favori que notre modèle voit plus serré (pattern KC/VKS/Heretics).

Sortie : WATCHLIST.md (racine Projet_Perso) + résumé console.

Usage :
    python -m src.update.watchlist
"""
from __future__ import annotations

import datetime as dt
import unicodedata
from pathlib import Path

from src.ingest.load_oracle import ROOT, load_config
from src.ingest.team_names import linked_names, name_key
from src.models.high_confidence import CONF_GAME  # seuil "haute confiance" (cf. backtest)
from src.update.bet_universe import is_bettable, universe
from src.update.elo import (RELIABLE_ACC, calibrate, compute_elo, competition_code, resolve_league,
                            series_prob, win_prob)

OUT_PATH = ROOT.parent / "WATCHLIST.md"
from src.update.paris import now_paris, to_paris  # noqa: E402
MIN_GAMES_CONF = 15                   # en dessous : cold-start, peu fiable
# Mots "bruit" ignorés pour le matching de noms (Gen.G Esports = Gen.G, etc.)
STOP_WORDS = {"esports", "esport", "gaming", "club", "team", "the", "pro"}


def _tokens(s: str) -> list[str]:
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    tok, cur = [], []
    for ch in s:
        if ch.isalnum():
            cur.append(ch)
        elif cur:
            tok.append("".join(cur))
            cur = []
    if cur:
        tok.append("".join(cur))
    return tok


def norm(s: str) -> str:
    """Nom normalisé complet (accents/casse/ponctuation retirés)."""
    return "".join(_tokens(s))


def norm_core(s: str) -> str:
    """Nom normalisé sans mots bruit (esports, gaming, team...) pour le fallback."""
    core = "".join(t for t in _tokens(s) if t not in STOP_WORDS)
    return core or norm(s)


# Tokens qui DISTINGUENT une équipe secondaire d'une principale : on interdit le match
# flou entre les deux (ex. "X Academy" ≠ "X", "Bilibili Gaming Junior" ≠ "Bilibili Gaming").
DISTINCT_TOKENS = {"academy", "junior", "youth", "jr", "dev", "challengers", "prospects", "b",
                   "blue", "stars", "nord", "hel", "pride", "tq", "fenix", "avarosa", "rising",
                   "nxt", "next", "talents", "trainee", "academia", "female", "women", "gc"}


def core_tokens(s: str) -> set[str]:
    """Ensemble des tokens 'cœur' (sans mots bruit) d'un nom."""
    toks = {t for t in _tokens(s) if t not in STOP_WORDS}
    return toks or set(_tokens(s))


def fuzzy_match(toks: set[str], team_tokens: dict[str, set[str]]) -> str | None:
    """Match tolérant aux sponsors ajoutés par le book/lolesports.

    Reconnaît une équipe dont les tokens cœur sont *inclus* dans le nom entrant (sponsor
    en plus, ex. "Team Liquid Alienware" → "Team Liquid", "Cloud9 Kia" → "Cloud9",
    "Xi'an Team WE" → "Team WE") ou l'inverse ("Keyd Stars" → "Vivo Keyd Stars").
    Ne renvoie un nom que si le match est NON ambigu (sinon None → reste non couvert).
    """
    if not toks:
        return None
    best, best_key, tie = None, None, False
    for team, ttoks in team_tokens.items():
        if not ttoks:
            continue
        inter = toks & ttoks
        if not inter:
            continue
        if inter != toks and inter != ttoks:        # aucune inclusion -> trop faible
            continue
        if (toks ^ ttoks) & DISTINCT_TOKENS:        # un côté est une équipe "Academy/Junior..."
            continue
        key = (len(inter), -len(toks ^ ttoks))      # + de tokens communs, puis + proche
        if best_key is None or key > best_key:
            best, best_key, tie = team, key, False
        elif key == best_key:
            tie = True
    return best if (best is not None and not tie) else None


# Noms des books / de Polymarket qui ne se déduisent pas du nom Oracle (clé = nom normalisé).
# Sans eux, ces équipes étaient confondues avec une autre : « Los Heretics » (l'académie, en
# LES) avec Team Heretics, « LOS » (LØS, CBLOL) avec Los Ratones.
# « KaBuM! Eports » : faute de frappe du calendrier lolesports 2027.
ALIASES = {"losheretics": "Team Heretics Academy", "los": "LØS",
           "kabumeports": "KaBuM! Esports"}


def alias_of(name: str, known) -> str | None:
    """Équipe connue désignée par un alias déclaré, ou par un autre de ses noms successifs
    (`src.ingest.team_names` : « RED Kalunga » = RED Canids, « KaBuM! Esports » = KaBuM! Ilha
    das Lendas), sinon None. Un nom qui existe tel quel dans `known` n'est pas un alias."""
    target = ALIASES.get(norm(name))
    if target in known:
        return target
    keys = linked_names(target or name)
    if len(keys) < 2:
        return None
    hits = [t for t in known if name_key(t) in keys]
    if len(hits) != 1 or name_key(hits[0]) == name_key(name):
        return None                        # aucun ou plusieurs noms connus : on ne devine pas
    return hits[0]


def same_team(x: str, y: str) -> bool:
    """Deux écritures de la MÊME équipe ? Tokens cœur identiques, ou inclus l'un dans l'autre
    (sponsor en plus) sans que la différence désigne une équipe secondaire.
    Un seul mot en commun ne suffit pas : « T1 Academy » n'est pas « T1 », « Eintracht
    Spandau » n'est pas « Eintracht Frankfurt »."""
    tx, ty = core_tokens(x), core_tokens(y)
    if not tx or not ty:
        return False
    if tx == ty:
        return True
    if ALIASES.get(norm(x)) == y or ALIASES.get(norm(y)) == x:
        return True                        # « LOS » (Polymarket) = LØS
    names = linked_names(x)                # ancien et nouveau nom de la même équipe
    if len(names) > 1 and name_key(y) in names:
        return True
    inter = tx & ty
    if inter != tx and inter != ty:
        return False
    return not ((tx ^ ty) & DISTINCT_TOKENS)


def orient(a: str, b: str, x: str, y: str) -> bool | None:
    """(x, y) est-il le match (a, b) ? True = même ordre, False = ordre inversé,
    None = autre match, ou impossible à dire (les deux sens conviennent)."""
    straight = same_team(a, x) and same_team(b, y)
    flipped = same_team(a, y) and same_team(b, x)
    if straight == flipped:
        return None
    return straight


def orient_loose(a: str, b: str, x: str, y: str) -> bool | None:
    """Comme `orient`, mais accepte en second recours un simple mot commun de chaque côté
    (les books abrègent et habillent les noms), à condition qu'UN SEUL sens convienne et
    qu'aucune équipe secondaire ne soit en jeu. Deux équipes qui partagent un mot
    (« Karmine Corp Blue » / « Ici Japon Corp ») ne donnent donc jamais un ordre au hasard."""
    strict = orient(a, b, x, y)
    if strict is not None:
        return strict

    def loose(p: str, q: str) -> bool:
        tp, tq = core_tokens(p), core_tokens(q)
        return bool(tp & tq) and not ((tp ^ tq) & DISTINCT_TOKENS)

    straight = loose(a, x) and loose(b, y)
    flipped = loose(a, y) and loose(b, x)
    if straight == flipped:
        return None
    return straight


def plausible(team: str, exact: bool, other: str, other_exact: bool, comp: str | None,
              home: dict) -> bool:
    """Une équipe reconnue « à peu près » (nom incomplet ou avec sponsor) est-elle crédible
    dans ce match ? « Los Heretics » (LES) ressemble à Team Heretics (LEC), « G2 HEL » à G2 :
    on ne garde l'équipe que si la compétition est bien SA ligue (ou un événement
    international), ou, compétition inconnue, si l'adversaire reconnu sans doute possible
    vient de la même ligue."""
    if exact:
        return True
    from src.update.elo import EVENT_LEAGUES
    if comp in EVENT_LEAGUES:
        return True
    if comp:
        return home.get(team) == comp
    return other_exact and home.get(other) == home.get(team)


MANUAL_PATH = ROOT / "data" / "manual_matches.yaml"


def _load_manual(days: int) -> list[dict]:
    """Matchs saisis à la main (data/manual_matches.yaml) pour les événements absents
    du calendrier lolesports (ex. Esports World Cup, tournois tiers hors-Riot).

    Fenêtre : de -12 h (matchs du jour déjà lancés, utile en live) à +`days` jours.
    """
    if not MANUAL_PATH.exists():
        return []
    try:
        import yaml
        data = yaml.safe_load(MANUAL_PATH.read_text(encoding="utf-8")) or {}
    except Exception as exc:  # noqa: BLE001
        print(f"[watchlist] manual_matches.yaml illisible ({exc})")
        return []
    now = dt.datetime.now(dt.timezone.utc)
    lo, hi = now - dt.timedelta(hours=12), now + dt.timedelta(days=days)
    out: list[dict] = []
    for m in data.get("matches", []) or []:
        try:
            when = dt.datetime.strptime(str(m["datetime"]), "%Y-%m-%d %H:%M:%S")
        except (KeyError, ValueError, TypeError):
            continue
        if not (lo <= when.replace(tzinfo=dt.timezone.utc) <= hi):
            continue
        if not m.get("team1") or not m.get("team2"):
            continue
        out.append({
            "team1": m["team1"], "team2": m["team2"],
            "datetime": when.strftime("%Y-%m-%d %H:%M:%S"),
            "bestof": m.get("bestof", 1),
            "overview": m.get("league") or m.get("overview") or "?",
            "tournament": m.get("tournament") or m.get("league"),
            "manual": True,
        })
    return out


def _fetch_upcoming(days: int) -> list[dict]:
    """lolesports en primaire, Leaguepedia en secours, + matchs manuels (events tiers)."""
    try:
        from src.update.lolesports import fetch_upcoming
        api = fetch_upcoming(days)
    except Exception as exc:  # noqa: BLE001
        print(f"[watchlist] lolesports indisponible ({exc}) -> fallback Leaguepedia")
        try:
            from src.update.leaguepedia import fetch_upcoming
            api = fetch_upcoming(days)
        except Exception as exc2:  # noqa: BLE001
            print(f"[watchlist] Leaguepedia aussi indisponible ({exc2})")
            api = []
    return api + _load_manual(days)


def _wins_needed(bestof) -> int:
    try:
        bo = int(bestof)
    except (TypeError, ValueError):
        bo = 1
    return {1: 1, 3: 2, 5: 3}.get(bo, (bo + 1) // 2)


def _fmt_paris(datetime_utc: str) -> str:
    try:
        d = to_paris(dt.datetime.strptime(datetime_utc, "%Y-%m-%d %H:%M:%S"))
        return d.strftime("%a %d/%m %H:%M")
    except (TypeError, ValueError):
        return str(datetime_utc)


def _paris_date(datetime_utc: str) -> str:
    """Date locale Paris (YYYY-MM-DD) du match, pour filtrer 'les matchs du jour'."""
    try:
        d = to_paris(dt.datetime.strptime(datetime_utc, "%Y-%m-%d %H:%M:%S"))
        return d.strftime("%Y-%m-%d")
    except (TypeError, ValueError):
        return ""


def _is_passed(datetime_utc: str, now_utc: dt.datetime) -> bool:
    """True si l'heure de départ du match est déjà dépassée (match en cours ou fini)."""
    try:
        d = dt.datetime.strptime(datetime_utc, "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc)
        return d < now_utc
    except (TypeError, ValueError):
        return False


def mark_started(rows: list[dict]) -> list[dict]:
    """Recalcule « passé » à l'instant présent. Les pages gardent le calendrier en cache
    15 à 30 minutes : sans ça, un match commencé depuis 20 minutes reste affiché « à venir »
    avec son pick et sa cote mini."""
    now = dt.datetime.now(dt.timezone.utc)
    return [{**r, "passed": r.get("passed", False) or _is_passed(r.get("datetime", ""), now)}
            for r in rows]


def engine_predictor(cfg: dict | None = None):
    """Le nouveau modèle (moteur précalculé du site), ou None : pas de moteur sur le disque,
    ou `betting.picks_model: elo` dans la configuration."""
    cfg = cfg or load_config()
    if (cfg.get("betting") or {}).get("picks_model", "v2") != "v2":
        return None
    try:
        from src.v2 import precompute
        eng = precompute.peek()
        return eng["predictor"] if eng else None
    except Exception:  # noqa: BLE001 - moteur illisible : on retombe sur l'Elo
        return None


def build_rows(days: int = 7, cfg: dict | None = None,
               predictor="auto") -> tuple[list[dict], list[dict]]:
    """Calcul pur (sans écriture fichier) : renvoie (covered, uncovered).

    Réutilisé par le front Streamlit. `covered` = matchs dont les 2 équipes sont dans
    notre data Elo ; `uncovered` = au moins une équipe non reconnue.

    `predictor` : le nouveau modèle (`src.v2.model.Predictor`). Avec lui, les probas
    (`p1`, `p2`, `p_game`) et les picks 🎯/⭐ viennent du NOUVEAU modèle ; celles de l'Elo
    d'équipe restent dans `p1_elo`, `p2_elo`, `p_game_elo`, et `model` vaut « v2 ».
    « auto » : le moteur précalculé s'il existe ; None : Elo seul (collecte, calendrier).
    """
    cfg = cfg or load_config()
    if isinstance(predictor, str):
        predictor = engine_predictor(cfg)
    state = compute_elo(cfg)
    elo, n, league, home = state["elo"], state["n"], state["league"], state["home"]
    reliability, shrink, global_rel = state["reliability"], state["shrink"], state["global_rel"]
    bet_leagues, bet_events = universe(cfg)
    idx_full = {norm(t): t for t in elo}
    idx_core = {norm_core(t): t for t in elo}  # peut écraser des collisions, acceptable
    team_tokens = {t: core_tokens(t) for t in elo}  # pour le matching tolérant aux sponsors

    def match(name: str) -> tuple[str | None, bool]:
        """(équipe, reconnue sans doute possible ?)"""
        hit = (alias_of(name, elo) or idx_full.get(norm(name))
               or idx_core.get(norm_core(name)))
        if hit:
            return hit, True
        return fuzzy_match(core_tokens(name), team_tokens), False

    def context(m: dict, a: str, b: str) -> tuple[float, float, str]:
        """Fiabilité + shrink + code ligue du match (pour calibrer la proba/le ⭐)."""
        code = (resolve_league(m.get("overview") or "", reliability)
                or resolve_league(m.get("tournament") or "", reliability))
        if code is None:  # fallback : ligue d'origine commune, sinon la plus chaotique des deux
            cand = [c for c in (home.get(a), home.get(b)) if c in reliability]
            code = min(cand, key=lambda c: reliability[c]) if cand else None
        rel = reliability.get(code, global_rel)
        shr = shrink.get(code, 1.0)
        return rel, shr, code or "?"

    matches = _fetch_upcoming(days=days)
    now_utc = dt.datetime.now(dt.timezone.utc)

    covered: list[dict] = []
    uncovered: list[dict] = []
    seen: set = set()
    for m in matches:
        a, exact_a = match(m["team1"])
        b, exact_b = match(m["team2"])
        comp = (competition_code(m.get("overview") or "")
                or competition_code(m.get("tournament") or ""))
        if (not a or not b or a == b
                or not plausible(a, exact_a, b, exact_b, comp, home)
                or not plausible(b, exact_b, a, exact_a, comp, home)):
            uncovered.append(m)
            continue
        key = (frozenset((a, b)), (m.get("datetime") or "")[:10])
        if key in seen:                       # doublon (ex. même match API + manuel)
            continue
        seen.add(key)
        wn = _wins_needed(m["bestof"])
        rel, shr, code = context(m, a, b)
        p_game_raw = win_prob(elo[a], elo[b])
        p_game = calibrate(p_game_raw, shr)          # aplati selon la fiabilité de la ligue
        p_series = series_prob(p_game, wn)
        conf = min(n[a], n[b]) >= MIN_GAMES_CONF
        reliable = rel >= RELIABLE_ACC
        pf_game = max(p_game, 1 - p_game)            # confiance du favori PAR GAME (calibrée)
        # cross-ligue = ligues d'ORIGINE différentes (pas la dernière compétition jouée :
        # après les Worlds, G2 « venait des WLDs » et Vitality « de la DCGI »)
        xleague = home.get(a) != home.get(b)
        # Pariable : on peut y miser ~100 € sans bouger le prix (cf. src.update.bet_universe).
        # La compétition est reconnue à son NOM, même sans calibration : un match d'EMEA
        # Masters entre deux équipes de LFL n'est pas pariable.
        bettable = is_bettable(comp or code, home.get(a), home.get(b),
                               leagues=bet_leagues, events=bet_events)
        # 🎯 Pick HAUTE CONFIANCE (~83 % hist.) : ligue fiable + favori ≥70 %/game,
        # data suffisante, pas de cross-ligue (cf. src.models.high_confidence), pariable.
        pf_raw = max(p_game_raw, 1 - p_game_raw)
        high_conf = (bettable and reliable and conf and not xleague
                     and pf_game >= CONF_GAME and pf_raw >= CONF_GAME)
        strong = (p_series >= 0.62 or p_series <= 0.38) and conf and reliable and bettable
        p_game_elo, p_series_elo, high_conf_elo, model = p_game, p_series, high_conf, "elo"
        unknown: dict[str, list] = {}     # équipe -> postes du cinq attendu sans titulaire connu
        if predictor is not None:
            # Nouveau modèle : le 🎯 est son favori à >= 70 % par game (côtés non connus),
            # avec assez de games, sans cross-ligue, sur une compétition pariable. Pas de
            # filtre « ligue fiable » : il est déjà calibré ligue par ligue.
            # Ni 🎯 ni ⭐ tant qu'un poste d'une des deux équipes n'a pas de titulaire connu
            # (joueur parti, remplaçant pas annoncé) : ce poste est compté au niveau moyen de
            # la ligue, la proba repose sur un joueur qui n'existe pas.
            try:
                from src.v2.lineups import UNKNOWN
                mm = predictor.matchup(a, b, int(m["bestof"] or 1), league=code)
                p_game = float(mm["games"]["Nouveau · v2 complet"])
                p_series = series_prob(p_game, wn)
                pf_game = max(p_game, 1 - p_game)
                for team, lu in zip((a, b), mm.get("lineups") or ()):
                    miss = [role for role, pid in (lu.get("lineup") or {}).items()
                            if str(pid).startswith(UNKNOWN)]
                    if miss:
                        unknown[team] = miss
                high_conf = bool(bettable and conf and not xleague and pf_game >= CONF_GAME
                                 and not unknown)
                strong = bool((p_series >= 0.62 or p_series <= 0.38) and conf and bettable
                              and not unknown)
                model = "v2"
            except Exception:  # noqa: BLE001 - équipe absente du moteur : Elo pour ce match
                pass
        covered.append({
            "when": _fmt_paris(m["datetime"]),
            "datetime": m["datetime"],
            "league": m.get("overview") or league.get(a) or league.get(b) or "?",
            "team1": a, "team2": b,
            "bestof": m["bestof"],
            "p1": p_series, "p2": 1 - p_series,
            "p1_elo": p_series_elo, "p2_elo": 1 - p_series_elo, "p_game_elo": p_game_elo,
            "high_conf_elo": high_conf_elo, "model": model, "unknown": unknown,
            "p1_raw": series_prob(p_game_raw, wn),    # avant calibration (info)
            "elo1": elo[a], "elo2": elo[b],
            "n1": n[a], "n2": n[b],
            "conf": conf,
            "rel": rel, "reliable": reliable, "league_code": code,
            "p_game": p_game, "pf_game": pf_game,
            "strong": strong,
            "high_conf": high_conf,
            "bettable": bettable,
            "league_a": league.get(a, "?"), "league_b": league.get(b, "?"),
            "xleague": xleague,  # Elo peu comparable (cf. KCB/PCIFIC)
            "tournament": m.get("tournament") or m.get("overview"),
            "manual": m.get("manual", False),
            "paris_date": _paris_date(m["datetime"]),
            "passed": _is_passed(m["datetime"], now_utc),
            "result_winner": (a if m.get("winner_side") == 1
                              else (b if m.get("winner_side") == 2 else None)),
            "score": m.get("score"),
        })

    covered.sort(key=lambda r: r["datetime"] or "")
    return covered, uncovered


def generate(days: int = 7, cfg: dict | None = None) -> dict:
    covered, uncovered = build_rows(days, cfg)
    _write_markdown(covered, uncovered, days)
    return {"covered": covered, "uncovered": uncovered, "path": OUT_PATH}


def _write_markdown(covered: list[dict], uncovered: list[dict], days: int) -> None:
    now = now_paris()
    lines = [
        "# Watchlist pré-match (auto)",
        "",
        f"> Généré le **{now:%Y-%m-%d %H:%M}** (Paris) · fenêtre **{days} j** · "
        f"{len(covered)} matchs couverts, {len(uncovered)} non couverts.",
        "",
        "**Méthode** : Elo toutes-ligues **K32 + marge de victoire (MOV)**, proba **calibrée par "
        "ligue** (aplatie là où le modèle est chaotique, cf. EM ~56 % d'accuracy). Signal *partiel* "
        "(pas de draft). **Usage** : comparer NOTRE proba à la **cote du book** dès qu'elle ouvre. "
        "Si le book **sur-cote un favori** qu'on voit plus serré → **value** (cf. KC @2.45, VKS @2.7, "
        "Heretics @2.60). ⚠️ **Poser le pari TÔT** (marché soft ouvert) = le vrai enjeu.",
        "",
        "Légende : 🎯 = **pick HAUTE CONFIANCE** (~83 % hist. : ligue fiable + favori **≥70 %/game** "
        "+ data ≥15 g + pas de x-ligue, cf. `HIGH_CONFIDENCE.md`). ⭐ = penchant fort fiable "
        "(proba série ≥62 %). 🌪️ = ligue **chaotique** (EM, LPL, LCS…) → proba peu fiable, "
        "**pas de 🎯/⭐ même à 70 %** (c'est là que Galions 3-0 Solary explose). "
        "⚠️x-ligue = Elo peu comparable (régions différentes).",
        "",
        "Aide-mémoire value : `edge = notre proba − 1/cote`. On ne fade **jamais** un favori à "
        "cote < ~1.2 (cf. paiN). On vise un **désaccord net sur cote équilibrée**.",
        "",
    ]
    hc = [r for r in covered if r.get("high_conf")]
    lines.append(f"## 🎯 Picks HAUTE CONFIANCE ({len(hc)}) — viser le vainqueur (~83 % hist.)")
    if hc:
        lines.append("| Quand (Paris) | Ligue | Match | BO | Favori (proba/game) | Proba série |")
        lines.append("|---|---|---|---|---|---|")
        for r in hc:
            fav = r["team1"] if r["p1"] >= 0.5 else r["team2"]
            lines.append(
                f"| {r['when']} | {r['league']} | {r['team1']} vs {r['team2']} | BO{r['bestof']} | "
                f"**{fav} {r['pf_game']*100:.0f}%/game** | {max(r['p1'], r['p2'])*100:.0f}% |"
            )
    else:
        lines.append("_Aucun match 🎯 dans la fenêtre (ligues fiables + favori ≥70 %/game). "
                     "Patiente : mieux vaut 0 pick qu'un faux favori en ligue chaotique._")
    lines += [
        "",
        "## Tous les matchs couverts",
        "",
        "| Quand (Paris) | Ligue | Match | BO | Notre proba | Elo | Fiab. | Cote 1 / 2 | Edge |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in covered:
        target = "🎯" if r.get("high_conf") else ""
        fav_strong = "⭐" if r.get("strong") else ""
        chaos = " 🌪️" if not r.get("reliable", True) else ""
        xflag = " ⚠️x-ligue" if r.get("xleague") else ""
        proba = f"**{r['team1']} {r['p1']*100:.0f}%** / {r['team2']} {r['p2']*100:.0f}%"
        elo = f"{r['elo1']:.0f} / {r['elo2']:.0f}"
        fiab = f"{r['rel']*100:.0f}%" + ("" if r["conf"] else f" ⚠️{min(r['n1'], r['n2'])}g")
        lines.append(
            f"| {r['when']} | {r['league']} | {r['team1']} vs {r['team2']} {target}{fav_strong}{chaos}{xflag} | "
            f"BO{r['bestof']} | {proba} | {elo} | {fiab} | _ / _ | _ |"
        )

    if uncovered:
        lines += [
            "",
            f"## Matchs non couverts ({len(uncovered)}) — équipes absentes de notre data",
            "*(noms Leaguepedia ≠ Oracle, ou ligue non collectée. À ignorer ou à mapper plus tard.)*",
            "",
        ]
        seen = set()
        for m in uncovered:
            key = (m["team1"], m["team2"])
            if key in seen:
                continue
            seen.add(key)
            lines.append(f"- {_fmt_paris(m['datetime'])} · {m.get('overview', '?')} · {m['team1']} vs {m['team2']}")

    OUT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    try:
        res = generate(days=7)
    except Exception as exc:  # noqa: BLE001
        print(f"[watchlist] API matchs indisponible : {exc}")
        return
    cov, unc = res["covered"], res["uncovered"]
    hc = [r for r in cov if r.get("high_conf")]
    print(f"[watchlist] {len(cov)} matchs couverts, {len(unc)} non couverts -> {res['path']}")
    print(f"\n  >>> {len(hc)} PICK(S) HAUTE CONFIANCE (~83% hist. : ligue fiable + favori >=70%/game) :")
    for r in hc:
        fav = r["team1"] if r["p1"] >= 0.5 else r["team2"]
        print(f"  >> {r['when']:14} {r['league']:6} {fav} {r['pf_game']*100:.0f}%/game "
              f"(serie {max(r['p1'], r['p2'])*100:.0f}%)  [{r['team1']} vs {r['team2']}]")
    if not hc:
        print("     (aucun -- mieux vaut 0 pick qu'un faux favori en ligue chaotique)")
    print("\n  Tous les prochains matchs (Elo K32+MOV, proba calibrée) :")
    for r in cov[:25]:
        flag = ">" if r.get("high_conf") else ("*" if r.get("strong") else
                                               ("~" if not r.get("reliable", True) else " "))
        conf = "" if r["conf"] else f" (cold-start {min(r['n1'], r['n2'])}g)"
        print(f"  {flag} {r['when']:14} {r['league']:6} {r['team1']} {r['p1']*100:4.0f}% - "
              f"{r['p2']*100:.0f}% {r['team2']}{conf}")


if __name__ == "__main__":
    main()
