"""Front Streamlit — ACCUEIL : matchs LoL à venir (toutes équipes) + notre proba Elo.

Page principale du projet. Affiche le calendrier des prochains jours (API lolesports)
avec NOTRE probabilité (Elo toutes-ligues), pour repérer à l'avance un favori que le
book va peut-être sur-coter (pattern KC / VKS / Heretics). Bouton 1-clic pour
rafraîchir la data (Google Drive) et le calendrier.

Lancer :
    .\\venv\\Scripts\\python.exe -m streamlit run app.py
"""
from __future__ import annotations

import os
import datetime as dt
from itertools import groupby

import pandas as pd
import streamlit as st

from src.ingest.load_oracle import ROOT, load_config

st.set_page_config(page_title="LoL — Matchs à venir", page_icon="📅", layout="wide")

from src.ui.auth import require_password  # noqa: E402 - doit suivre set_page_config

require_password()

# Déploiement cloud : expose les secrets Streamlit via os.environ (load_key lit l'env).
try:
    for _k in ("ANTHROPIC_API_KEY", "ODDS_API_KEY"):
        if not os.environ.get(_k) and _k in st.secrets:
            os.environ[_k] = str(st.secrets[_k])
except Exception:
    pass


# ⚠️ st.cache_data ne "voit" QUE les modifs de load_watchlist, pas celles des fonctions
# appelées (build_rows, lolesports…). On ajoute un n° de schéma à incrémenter dès que la
# structure des lignes change (ex. ajout de result_winner/score) pour invalider le cache
# au déploiement — sinon l'app sert d'anciennes lignes sans les nouveaux champs.
WATCHLIST_SCHEMA = 4


@st.cache_data(ttl=1800, show_spinner="Pronostics + récupération des matchs (lolesports)...")
def load_watchlist(days: int, schema: int = WATCHLIST_SCHEMA):
    from src.update.watchlist import build_rows
    return build_rows(days)


@st.cache_data(ttl=900, show_spinner="Recherche des marchés Polymarket (1re fois ~20 s)...")
def load_polymarket(covered: list[dict]) -> dict:
    """Cotes Polymarket par match : {(team1, team2, datetime): {value_team, edge, url, actionable}}."""
    from src.update.polymarket import enrich
    out = {}
    for r in enrich(covered):
        if "pm" in r:
            out[(r["team1"], r["team2"], r.get("datetime", ""))] = {
                "value_team": r["value_team"], "edge": r["edge"],
                "our_p": r["our_p"], "mkt_p": r["mkt_p"],
                "url": r["pm"]["url"], "actionable": r.get("actionable", False),
            }
    return out


@st.cache_data(ttl=900, show_spinner="Scan des cotes book (odds-api.io)…")
def load_oddsapi(days: int) -> list[dict]:
    """Matchs LoL cotés chez les books (odds-api.io) enrichis de notre proba + edge."""
    from src.update.oddsapi import load_key, scan
    if not load_key():
        return []
    try:
        return scan(days=days)
    except Exception:  # noqa: BLE001
        return []


@st.cache_data(ttl=300)
def data_info():
    cfg = load_config()
    p = ROOT / cfg["data"]["oracle_csv"]
    if not p.exists():
        return None, 0.0
    mtime = dt.datetime.fromtimestamp(p.stat().st_mtime).strftime("%d/%m %H:%M")
    return mtime, p.stat().st_size / 1e6


def _fav(r: dict):
    if r["p1"] >= r["p2"]:
        return r["team1"], r["p1"], r["team2"], r["p2"], r["elo1"], r["elo2"]
    return r["team2"], r["p2"], r["team1"], r["p1"], r["elo2"], r["elo1"]


def _breakeven(p: float) -> float:
    """Cote plancher (break-even) = 1/proba : il faut une cote STRICTEMENT au-dessus
    pour être rentable sur la durée. Ex. proba 80 % -> 1/0,80 = 1.25 (en dessous = perte).
    """
    return 1.0 / p if p and p > 0 else float("inf")


def _verdict_html(r: dict, fav: str) -> str:
    """Verdict d'un match passé : ✅ prévu OK / ❌ raté / ⏳ indispo (score inclus)."""
    winner = r.get("result_winner")
    score = f" ({r['score']})" if r.get("score") else ""
    if winner:
        if winner == fav:
            return f"<span style='color:#3ddc84;font-weight:600'>✅ prévu OK{score}</span>"
        return (f"<span style='color:#ff6b6b;font-weight:600'>❌ raté{score} — "
                f"{winner} a gagné</span>")
    return "<span style='color:#9aa0a6'>⏳ en cours / résultat indispo</span>"


def _fmt_day(d: str) -> str:
    """'2026-07-30' -> 'Thu 30/07' (cohérent avec l'affichage de l'heure)."""
    try:
        return dt.datetime.strptime(d, "%Y-%m-%d").strftime("%a %d/%m")
    except (TypeError, ValueError):
        return d or "?"


def refresh_data():
    with st.status("Mise à jour…", expanded=True) as status:
        st.write("Téléchargement de la data (Google Drive)…")
        try:
            from src.update.download_data import download_latest
            download_latest()
            st.write("✅ Data Oracle's Elixir à jour.")
        except Exception as exc:  # noqa: BLE001
            st.write(f"⚠️ Drive indisponible ({exc}). On garde la data locale.")
        load_watchlist.clear()
        data_info.clear()
        status.update(label="Terminé.", state="complete")


def main() -> None:
    st.title("📅 Matchs LoL à venir — nos picks")

    top = st.columns([2.2, 1.4, 1.4, 3])
    with top[0]:
        if st.button("🔄 Actualiser données + matchs", type="primary", width="stretch"):
            refresh_data()
            st.rerun()
    with top[1]:
        days = st.selectbox("Fenêtre", [3, 5, 7, 10, 14], index=2, format_func=lambda d: f"{d} jours")
    with top[2]:
        mtime, size = data_info()
        st.metric("Data OE", mtime or "—", help=f"{size:.0f} Mo" if size else "fichier absent")

    try:
        covered, uncovered = load_watchlist(days)
        from src.update.watchlist import mark_started
        covered = mark_started(covered)        # le cache ne doit pas figer « à venir »
    except Exception as exc:  # noqa: BLE001
        st.error(f"Impossible de récupérer le calendrier : {exc}")
        st.stop()

    if not covered:
        st.warning("Aucun match couvert sur la fenêtre (beaucoup de playoffs 'TBD' en ce moment, "
                   "ou équipes hors data). Élargis la fenêtre ou réessaie plus tard.")
    strong = [r for r in covered if r.get("strong")]

    k = st.columns(4)
    k[0].metric("Matchs couverts", len(covered))
    k[1].metric("Penchants forts ⭐", len(strong), help="favori ≥62 %, data fiable ET ligue prévisible")
    k[2].metric("Non couverts", len(uncovered), help="équipe(s) hors de notre data")
    k[3].metric("Ligues", len({r["league"] for r in covered}))

    n_v2 = sum(1 for r in covered if r.get("model") == "v2")
    if n_v2 == len(covered):
        st.caption(
            "Probas et picks du **nouveau modèle** depuis le 18/11/2026 : joueur par joueur "
            "(effectif à jour après transferts), face-à-face, objectifs, lieu, soloQ. Signal "
            "d'avant-match, sans la draft. On ne parie **jamais** un favori à cote < ~1,2. "
            "🌪️ = ligue où l'ancien modèle (Elo d'équipe) était peu fiable ; son Elo reste affiché "
            "pour comparaison.")
    else:
        st.warning(
            f"{len(covered) - n_v2} match(s) sur {len(covered)} sont pronostiqués par l'**ancien "
            "modèle** (Elo d'équipe) : le moteur du nouveau modèle n'est pas disponible ou "
            "l'équipe lui est inconnue.")

    # Effectif incomplet : un poste sans titulaire connu est compté au niveau moyen de la
    # ligue ; ces matchs n'ont ni 🎯 ni ⭐ tant que le joueur n'est pas annoncé.
    _roles = {"top": "top", "jng": "jungle", "mid": "mid", "bot": "bot", "sup": "support"}
    _missing: dict[str, list] = {}
    for r in covered:
        if not r.get("passed"):
            for team, roles in (r.get("unknown") or {}).items():
                _missing.setdefault(team, roles)
    if _missing:
        st.warning(
            "**Effectif incomplet** : titulaire pas encore connu pour "
            + " ; ".join(f"**{t}** ({', '.join(_roles.get(x, x) for x in roles)})"
                         for t, roles in sorted(_missing.items()))
            + ". Le poste est compté au niveau moyen de la ligue : pas de 🎯 ni de ⭐ sur leurs "
              "matchs tant que le joueur n'est pas annoncé (effectifs relus toutes les 6 h).")

    # --- 🎯 À chasser (DU JOUR) : nos favoris confiants = candidats value ---
    from src.update.paris import now_paris
    _today = now_paris().strftime("%Y-%m-%d")
    strong_today = [r for r in strong if r.get("paris_date") == _today]
    if strong_today:
        _upcoming = [r for r in strong_today if not r.get("passed")]
        _done = [r for r in strong_today if r.get("passed")]
        with st.container(border=True):
            st.markdown("### 🎯 À chasser — nos favoris confiants **du jour** (candidats *value*)")
            st.caption(
                "Le pattern gagnant = le **book met NOTRE favori en outsider** sur une ligne "
                "**équilibrée** (jamais < 1,2). Ex. **Heretics 0-2 KCB** : book KCB favori (1.45), "
                "nous Heretics 65 % → on était sur l'outsider gagnant. "
                "⚠️ = matchup **cross-ligue** (Elo moins comparable). "
                "Les matchs **déjà passés** du jour restent affichés, en **grisé**."
            )
            for r in sorted(_upcoming, key=lambda x: x["datetime"]):
                fav, p_fav, und, _pu, _ea, _eb = _fav(r)
                x = " · ⚠️ **cross-ligue**" if r["xleague"] else ""
                be = _breakeven(p_fav)
                st.markdown(
                    f"- **{r['when']}** · {r['league']} · BO{r['bestof']} — "
                    f"notre favori **{fav} ({p_fav*100:.0f}%)** vs {und}{x} — "
                    f"cote mini **{be:.2f}**  \n"
                    f"  → *value SI le book cote {fav} **au-dessus de {be:.2f}***"
                )
            if _done:
                st.markdown("**Déjà passés aujourd'hui** — vérif de notre prévision :")
            for r in sorted(_done, key=lambda x: x["datetime"]):
                fav, p_fav, und, _pu, _ea, _eb = _fav(r)
                st.markdown(
                    f"<div style='opacity:.8'>🕓 {r['when']} · {r['league']} · BO{r['bestof']} — "
                    f"favori <b>{fav} ({p_fav*100:.0f}%)</b> vs {und} → {_verdict_html(r, fav)}</div>",
                    unsafe_allow_html=True,
                )
            if not _upcoming:
                st.caption("_Tous les matchs « à chasser » du jour sont déjà passés (vérif ci-dessus)._")

    # --- 📅 Tous les matchs de la fenêtre : à venir + déjà passés (avec résultat) ---
    all_matches = sorted(covered, key=lambda r: r["datetime"] or "")
    _n_up = sum(1 for r in all_matches if not r.get("passed"))
    _n_done = len(all_matches) - _n_up
    with st.container(border=True):
        st.markdown(f"### 📅 Tous les matchs — fenêtre **{days} j** "
                    f"({len(all_matches)} · {_n_up} à venir, {_n_done} passés)")
        st.caption("Du plus proche au plus lointain, groupés par jour. "
                   "🎯 = pick haute confiance · ⭐ = penchant fort · 🌪️ = ligue chaotique. "
                   "Les matchs **déjà passés** restent affichés en **grisé** avec le résultat.")
        if not all_matches:
            st.info("Aucun match sur cette fenêtre.")
        else:
            for _day, _grp in groupby(all_matches, key=lambda r: r.get("paris_date")):
                _grp = list(_grp)
                _done_n = sum(1 for r in _grp if r.get("passed"))
                _lbl = f"📆 {_fmt_day(_day)} — {len(_grp)} matchs"
                if _done_n:
                    _lbl += f" · {_done_n} passés"
                with st.expander(_lbl, expanded=(_day == _today)):
                    for r in _grp:
                        fav, p_fav, und, _pu, _ea, _eb = _fav(r)
                        xl = " ⚠️x-ligue" if r.get("xleague") else ""
                        if r.get("passed"):
                            st.markdown(
                                f"<div style='opacity:.6'>🕓 <b>{r['when'][-5:]}</b> · {r['league']} · "
                                f"BO{r['bestof']} — {fav} {p_fav*100:.0f}% vs {und}{xl} → "
                                f"{_verdict_html(r, fav)}</div>",
                                unsafe_allow_html=True,
                            )
                        else:
                            mark = ("🎯" if r.get("high_conf") else
                                    ("⭐" if r.get("strong") else
                                     ("🌪️" if not r.get("reliable", True) else "•")))
                            be = _breakeven(p_fav)
                            st.markdown(
                                f"{mark} **{r['when'][-5:]}** · {r['league']} · BO{r['bestof']} — "
                                f"**{fav} {p_fav*100:.0f}%** vs {und}{xl} · cote mini {be:.2f}"
                            )

    # --- Filtres ---
    leagues = sorted({r["league"] for r in covered})
    f = st.columns([2.6, 1.2, 1.0, 1.2, 1.4])
    sel_leagues = f[0].multiselect("Ligues", leagues, default=leagues)
    only_pick = f[1].toggle("🎯 Picks", value=False,
                            help="Nouveau modèle : compétition pariable + data ≥15 g + favori "
                                 "≥70 % par game (hors cross-ligue). Mesuré le 18/11/2026 sans "
                                 "regard vers l'avenir : le favori gagne 76 % des games "
                                 "(1 136 games) et 82 % des séries (502 séries).")
    only_strong = f[2].toggle("⭐ forts", value=False)
    only_conf = f[3].toggle("Data fiable", value=False)
    pm_on = f[4].toggle("Cotes Polymarket", value=True,
                        help="Croise avec les marchés Polymarket (matchs réellement pariables)")

    pm_map = {}
    if pm_on:
        try:
            pm_map = load_polymarket(covered)
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Polymarket indisponible ({exc}) — tableau sans cotes.")

    rows = []
    for r in covered:
        if r["league"] not in sel_leagues:
            continue
        if only_conf and not r["conf"]:
            continue
        fav, p_fav, und, _p_und, elo_fav, elo_und = _fav(r)
        is_strong = r.get("strong", False)
        # même règle que le détail du match et que le bilan : favori >= 70 % PAR GAME
        # (un seuil de 65 % sur la série laissait passer un BO5 à 58 % par game)
        is_pick = bool(r.get("high_conf", False))
        if only_pick and not is_pick:
            continue
        if only_strong and not is_strong:
            continue
        sig = "🎯" if is_pick else ("⭐" if is_strong else ("🌪️" if not r.get("reliable", True) else ""))
        row = {
            "Signal": sig,
            "Quand (Paris)": ("✅ " if r.get("passed") else "") + r["when"],
            "Ligue": r["league"],
            "Match": f"{r['team1']} vs {r['team2']}",
            "BO": f"BO{r['bestof']}",
            "Notre favori": fav,
            "P(favori)": round(p_fav * 100),
            "Cote mini": round(_breakeven(p_fav), 2),
            "Fiab. ligue": round(r.get("rel", 0) * 100),
            "Elo (fav / autre)": f"{elo_fav:.0f} / {elo_und:.0f}",
            "X-ligue": "⚠️" if r["xleague"] else "",
            "Data": "✅" if r["conf"] else f"⚠️ {min(r['n1'], r['n2'])}g",
        }
        if pm_on:
            pm = pm_map.get((r["team1"], r["team2"], r.get("datetime", "")))
            if pm:
                row["Value PM"] = f"{pm['value_team']} {pm['edge']*100:+.1f} pts"
                row["PM"] = "✅" if pm.get("actionable") else "—"
                row["Lien PM"] = pm["url"]
            else:
                row["Value PM"], row["PM"], row["Lien PM"] = "non coté", "", None
        rows.append(row)

    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(
            df, width="stretch", hide_index=True,
            column_config={
                "Signal": st.column_config.TextColumn(width="small"),
                "P(favori)": st.column_config.ProgressColumn(
                    "P(favori)", help="Proba calibrée de notre favori",
                    format="%d%%", min_value=0, max_value=100),
                "Cote mini": st.column_config.NumberColumn(
                    "Cote mini", help="Cote break-even = 1/proba. Il faut une cote STRICTEMENT "
                    "au-dessus pour être rentable sur la durée (ex. 80 % → 1.25, 65 % → 1.54).",
                    format="%.2f"),
                "Fiab. ligue": st.column_config.ProgressColumn(
                    "Fiab. ligue", help="Accuracy historique du modèle dans cette ligue "
                    "(≥62 % = fiable, sinon 🌪️ chaotique)",
                    format="%d%%", min_value=0, max_value=100),
                "Lien PM": st.column_config.LinkColumn("Lien PM", display_text="ouvrir"),
            },
        )
        st.caption(
            "🎯 = nouveau modèle : compétition pariable + data ≥15 g + favori ≥70 % par game, hors "
            "cross-ligue → le favori gagne **76 %** des games et **82 %** des séries (1 136 games, "
            "502 séries, mesuré le 18/11/2026 sans regard vers l'avenir). Au prix Polymarket, ces "
            "picks sont à l'équilibre (−1,0 %, entre −5,4 % et +3,2 %) : gagner souvent ne suffit "
            "pas, il faut une cote au-dessus de la cote mini. "
            "**Cote mini** = cote plancher (1/proba) : parie **uniquement au-dessus**, sinon perte à "
            "long terme même en ayant souvent raison. "
            "**Value PM** = côté où notre proba dépasse le plus le prix Polymarket ; "
            "✅ = edge ≥4 pts ET ligue fiable ET data OK (cf. `WATCHLIST_PARIABLE.md`)."
        )
    else:
        st.info("Aucun match avec ces filtres.")

    _oddsapi_section(days)
    _value_calculator(covered)

    if uncovered:
        with st.expander(f"⚠️ {len(uncovered)} matchs non couverts (équipes hors data)"):
            seen = set()
            for m in uncovered:
                key = (m["team1"], m["team2"])
                if key in seen:
                    continue
                seen.add(key)
                st.write(f"- {m.get('overview', '?')} · **{m['team1']}** vs **{m['team2']}**")
            st.caption("Causes : nom ≠ Oracle (suffixe sponsor…), ligue non collectée, ou event tiers (EWC).")


def _oddsapi_section(days: int) -> None:
    """Cotes book réelles (odds-api.io) croisées avec notre modèle."""
    from src.update.oddsapi import BOOKMAKERS, load_key
    st.divider()
    with st.container(border=True):
        st.markdown("### 💰 Cotés chez les books (odds-api.io)")
        if not load_key():
            st.info("Pas de clé odds-api.io (fichier `oddsapi.key`). Section désactivée.")
            return
        st.caption(
            f"Couverture LoL **limitée** (books : {', '.join(BOOKMAKERS)}) — surtout EM / LCS / "
            "Asia Masters / VCS. Complément de Polymarket. **✅ value actionnable** = edge ≥4 pts "
            "**ET** ligue fiable **ET** data ≥15 g **ET** pas cross-ligue. 🌪️ chaos / ⚠️ x-ligue "
            "= **à ignorer** (le book y a presque toujours raison, cf. backtest EM)."
        )
        try:
            rows = load_oddsapi(days)
        except Exception as exc:  # noqa: BLE001
            st.warning(f"odds-api.io indisponible ({exc}).")
            return
        if not rows:
            st.info("Aucun match LoL coté chez ces books en ce moment.")
            return

        data = []
        for r in rows:
            if not r.get("resolved"):
                data.append({"Signal": "", "Quand (Paris)": r["when"], "Ligue": r["league"],
                             "Match": f"{r['home']} vs {r['away']}", "BO": f"BO{r['bestof']}",
                             "Value": "hors data Elo", "Notre p": None, "Marché": None,
                             "Edge (pts)": None, "Confiance": "—"})
                continue
            if r.get("trust"):
                conf = "✅ fiable"
            elif not r.get("reliable", True):
                conf = "🌪️ chaos"
            elif r.get("xleague"):
                conf = "⚠️ x-ligue"
            else:
                conf = f"⚠️ {min(r['n1'], r['n2'])}g"
            sig = ("✅" if r.get("actionable")
                   else ("🌪️" if not r.get("reliable", True)
                         else ("⚠️x" if r.get("xleague") else "")))
            data.append({
                "Signal": sig, "Quand (Paris)": r["when"], "Ligue": r["league"],
                "Match": f"{r['team1']} vs {r['team2']}", "BO": f"BO{r['bestof']}",
                "Value": (f"{r['value_team']} @{r['best_odd']:.2f}" if r.get("has_value") else "—"),
                "Notre p": round((r.get("our_p") or 0) * 100),
                "Marché": round((r.get("mkt_p") or 0) * 100),
                "Edge (pts)": round(r["edge"] * 100, 1) if r.get("edge") is not None else None,
                "Confiance": conf,
            })
        st.dataframe(
            pd.DataFrame(data), hide_index=True, width="stretch",
            column_config={
                "Notre p": st.column_config.NumberColumn("Notre p", format="%d%%"),
                "Marché": st.column_config.NumberColumn("Marché", format="%d%%"),
            },
        )
        act = [r for r in rows if r.get("actionable")]
        if act:
            for r in act:
                st.success(
                    f"✅ **{r['value_team']} @{r['best_odd']:.2f}** · {r['when']} · {r['league']} "
                    f"— notre {r['our_p']*100:.0f}% vs marché {r['mkt_p']*100:.0f}% "
                    f"(edge **{r['edge']*100:+.1f} pts**). Pose tôt."
                )
        else:
            st.caption(
                "ℹ️ Aucune **value actionnable** aujourd'hui — cohérent avec la discipline : "
                "les matchs cotés sont en EM/Asia (chaos/cross-région) où le book est juste. "
                "Le vrai usage ici = le **live in-map** (page « Série en cours »)."
            )


def _value_calculator(covered: list[dict]) -> None:
    st.divider()
    st.subheader("🧮 Calculateur de value (saisis les cotes du book)")
    if not covered:
        return
    labels = [f"{r['when']} · {r['team1']} vs {r['team2']} (BO{r['bestof']})" for r in covered]
    i = st.selectbox("Match", range(len(covered)), format_func=lambda j: labels[j])
    r = covered[i]

    if not r.get("reliable", True):
        st.warning(
            f"🌪️ **Ligue chaotique** ({r.get('league_code', r['league'])} ≈ {r.get('rel', 0)*100:.0f}% "
            "d'accuracy historique) : même nos « favoris » y gagnent à peine plus que pile/face. "
            "La proba est déjà **aplatie** (calibration), mais reste prudent — c'est là que le book "
            "se trompe (value possible) MAIS aussi là qu'on se trompe le plus. **Value franche only.**"
        )
    if r.get("xleague"):
        st.warning(
            f"⚠️ Matchup **cross-ligue** ({r['league_a']} vs {r['league_b']}) : les Elo sont peu "
            "comparables → fiabilité réduite. C'est le piège **KCB 53 % vs PCIFIC** (book @1.02 avait "
            "raison). N'y vois une value que sur un **gros** désaccord + cote équilibrée (jamais < 1,2)."
        )

    c = st.columns(2)
    o1 = c[0].number_input(f"Cote {r['team1']}", min_value=1.01, max_value=51.0, value=2.00, step=0.05)
    o2 = c[1].number_input(f"Cote {r['team2']}", min_value=1.01, max_value=51.0, value=2.00, step=0.05)

    inv1, inv2 = 1 / o1, 1 / o2
    book1 = inv1 / (inv1 + inv2)
    for side, team, p_model, o, book, o_other in (
        ("1", r["team1"], r["p1"], o1, book1, o2),
        ("2", r["team2"], r["p2"], o2, 1 - book1, o1),
    ):
        edge = p_model - 1 / o  # EV vs cote brute
        be = _breakeven(p_model)
        cols = st.columns([2, 1, 1, 1, 1, 2])
        cols[0].markdown(f"**{team}**")
        cols[1].metric("Notre proba", f"{p_model*100:.0f}%")
        cols[2].metric("Cote mini", f"{be:.2f}", help="Break-even = 1/proba. Parie au-dessus.")
        cols[3].metric("Book (dévig.)", f"{book*100:.0f}%")
        cols[4].metric("Edge (EV)", f"{edge*100:+.0f}%")
        # Verdict (règles du journal)
        if o_other < 1.20:
            verdict = "⛔ en face d'un favori court (< 1,20) — on ne fade jamais (piège)"
        elif o < 1.20:
            verdict = "⛔ favori court (< 1,20) — cote trop basse, value rare"
        elif edge > 0.03:
            verdict = f"✅ VALUE — cote {o:.2f} > mini {be:.2f} (poser tôt !)"
        elif edge > 0:
            verdict = "🟡 léger +EV — couvre à peine la vig, prudence"
        else:
            verdict = f"❌ −EV — il faut une cote > {be:.2f}"
        cols[5].markdown(f"<div style='margin-top:.6rem'>{verdict}</div>", unsafe_allow_html=True)

    st.caption(
        "Edge = notre proba − (1 / cote). Value si > +3 %. ⚠️ Prono d'avant-match (sans draft) : "
        "sur une ligue molle où le book sur-cote un favori après une grosse game, l'écart est exploitable ; "
        "sinon le book est souvent juste. La **draft en live** reste le complément le plus fort."
    )


if __name__ == "__main__":
    main()
