"""Chargement et filtrage des données Oracle's Elixir.

Lit le CSV brut, filtre selon config.yaml (ligues, année, date_min) et affiche
un résumé qui sert de sanity-check vs Gol.gg (nb games, winrate bleu, durée moyenne).

Usage :
    python -m src.ingest.load_oracle
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


OE_FILE = "{year}_LoL_esports_match_data_from_OraclesElixir.csv"
SEASON_MIN_BYTES = 10_000     # une poignée de games : la saison a commencé
# Saison « jeune » : fichier de moins de 25 Mo (~3 000 games, vers fin mars). Tant qu'elle
# l'est, tout ce qui ne lit que « la saison en cours » (Elo d'équipe de la saison, équipes
# reconnues dans le calendrier, tables de matchs, notes de champions) lit aussi la saison
# précédente : sinon, à la reprise de janvier, aucune équipe n'a encore joué et plus rien
# n'est reconnu ni noté.
YOUNG_SEASON_BYTES = 25_000_000


def is_season_file(path: Path) -> bool:
    """Un vrai CSV Oracle's Elixir (en-tête `gameid`), même tout petit (début de saison)."""
    try:
        if path.stat().st_size < SEASON_MIN_BYTES:
            return False
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return "gameid" in f.readline().lower()
    except OSError:
        return False


def resolve_season(cfg: dict) -> dict:
    """Passe seule à la saison suivante dès que son fichier Oracle's Elixir est dans data/raw.

    `config.yaml` donne la saison de départ (`scope.year`, `data.oracle_csv`). Si le fichier
    de l'année suivante est là (la collecte le télécharge dès qu'Oracle's Elixir le publie,
    voir `src.update.download_data.roll_season`), il devient la saison en cours et l'ancienne
    rejoint `data.history_years`. Rien à modifier à la main en janvier, et tant que le
    fichier n'existe pas tout continue sur la saison précédente.

    `scope.config_year` garde l'année écrite dans le fichier de configuration.
    """
    data, scope = cfg.get("data") or {}, cfg.get("scope") or {}
    base = int(scope.get("year") or 0)
    if not base or not data.get("oracle_csv"):
        return cfg
    scope["config_year"] = base
    rel = Path(data["oracle_csv"])
    year = base
    while is_season_file(ROOT / rel.with_name(OE_FILE.format(year=year + 1))):
        year += 1
    if year == base:
        return cfg
    data["oracle_csv"] = rel.with_name(OE_FILE.format(year=year)).as_posix()
    data["history_years"] = sorted(set(data.get("history_years") or []) | set(range(base, year)))
    scope["year"] = year
    date_min = scope.get("date_min")
    if date_min:                                   # « 2026-01-01 » -> « 2027-01-01 »
        date_min = str(date_min)
        scope["date_min"] = f"{int(date_min[:4]) + year - base}{date_min[4:]}"
    return cfg


def load_config(path: str | Path | None = None) -> dict:
    cfg_path = Path(path) if path else ROOT / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        return resolve_season(yaml.safe_load(f))


def is_young(path: Path) -> bool:
    """La saison de ce fichier vient-elle de commencer ? (voir YOUNG_SEASON_BYTES)"""
    try:
        return path.stat().st_size < YOUNG_SEASON_BYTES
    except OSError:
        return False


def season_files(cfg: dict, history: bool = True) -> list[tuple[int, Path]]:
    """(saison, fichier) à rejouer, de la plus ancienne à la saison en cours.

    Les saisons passées (`data.history_years`) servent à ne pas repartir de zéro en
    janvier : notes des joueurs et des équipes, pools, expérience, entraînement du
    modèle. Elles sont facultatives : un fichier absent est simplement ignoré.

    `history=False` : la saison en cours seule, précédée de la saison d'avant tant que la
    saison en cours est jeune (`is_young`).
    """
    current = ROOT / cfg["data"]["oracle_csv"]
    year = int(cfg["scope"].get("year") or 0)
    years = cfg["data"].get("history_years") or [] if history else \
        ([year - 1] if is_young(current) else [])
    out = []
    for y in sorted(set(years)):
        p = current.with_name(OE_FILE.format(year=y))
        if y < year and p != current and p.exists():
            out.append((int(y), p))
    return out + [(year, current)]


def read_seasons(cfg: dict, usecols: set[str] | None = None,
                 dtype: dict | None = None, history: bool = True) -> pd.DataFrame:
    """Lit les CSV de `season_files` bout à bout, avec une colonne `season`.

    Lecture frugale : seules les colonnes `usecols` sont gardées en mémoire.
    """
    frames = []
    for year, path in season_files(cfg, history):
        df = pd.read_csv(path, low_memory=False, dtype=dtype,
                         usecols=(lambda c: c.strip() in usecols) if usecols else None)
        df.columns = [c.strip() for c in df.columns]
        df["season"] = year
        frames.append(df)
    if len(frames) == 1:
        return frames[0]
    df = pd.concat(frames, ignore_index=True)
    if "gameid" in df.columns:
        # Une game présente dans deux fichiers ne doit être rejouée qu'une fois.
        last = df.groupby("gameid")["season"].transform("max")
        df = df[(df["season"] == last) | df["gameid"].isna()].reset_index(drop=True)
    return df


def load_oracle(cfg: dict) -> pd.DataFrame:
    """Charge le CSV Oracle's Elixir et applique les filtres de périmètre."""
    csv_path = ROOT / cfg["data"]["oracle_csv"]
    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV introuvable : {csv_path}\n"
            "-> Télécharge le fichier sur oracleselixir.com (Tools > Downloads) "
            "et place-le dans data/raw/."
        )

    # patch lu en texte pour ne pas perdre le zéro final (16.10 != 16.1)
    # Saison en cours, plus la précédente tant que la saison est jeune (`season_files`).
    df = read_seasons(cfg, dtype={"patch": "string"}, history=False)
    seasons = sorted(int(y) for y in df["season"].unique())

    # Filtres de périmètre
    leagues = cfg["scope"].get("leagues")
    if leagues:
        df = df[df["league"].isin(leagues)]
    year = cfg["scope"].get("year")
    if year:
        df = df[df["year"].isin(seasons)]

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    date_min = cfg["scope"].get("date_min")
    if date_min:
        back = pd.DateOffset(years=int(year) - seasons[0]) if year else pd.DateOffset(0)
        df = df[df["date"] >= pd.to_datetime(date_min) - back]

    return df.reset_index(drop=True)


def summarize(df: pd.DataFrame) -> None:
    """Affiche un résumé à comparer aux chiffres Gol.gg."""
    team_rows = df[df["position"].str.lower() == "team"].copy()

    n_games = df["gameid"].nunique()
    games = team_rows.drop_duplicates("gameid")
    avg_len_min = games["gamelength"].mean() / 60 if "gamelength" in games else float("nan")

    blue = team_rows[team_rows["side"].str.lower() == "blue"]
    blue_wr = blue["result"].mean() * 100 if len(blue) else float("nan")

    date_min = df["date"].min()
    date_max = df["date"].max()

    print("=" * 56)
    print("  RÉSUMÉ ORACLE'S ELIXIR (sanity-check vs Gol.gg)")
    print("=" * 56)
    print(f"  Ligues          : {sorted(df['league'].unique())}")
    print(f"  Nombre de games : {n_games}")
    print(f"  Période         : {date_min:%Y-%m-%d} -> {date_max:%Y-%m-%d}")
    print(f"  Durée moyenne   : {int(avg_len_min)}:{int((avg_len_min % 1) * 60):02d}")
    print(f"  Winrate BLEU    : {blue_wr:.1f}%  (rouge : {100 - blue_wr:.1f}%)")
    print(f"  Lignes totales  : {len(df)}  (12/game : {len(df) / max(n_games, 1):.1f})")
    print("=" * 56)
    print("  Rappel cible Gol.gg : 329 games, 56.8% bleu, 31:55")
    print("=" * 56)


def main() -> None:
    cfg = load_config()
    df = load_oracle(cfg)
    summarize(df)


if __name__ == "__main__":
    main()
