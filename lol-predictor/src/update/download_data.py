"""Télécharge le CSV Oracle's Elixir de la saison en cours depuis Google Drive.

Le fichier est mis à jour quotidiennement par Oracle's Elixir ; son ID Drive est
stable (config.yaml -> data.oracle_drive_id pour la saison écrite dans la configuration ;
les saisons suivantes sont trouvées dans le dossier public, voir `roll_season`).

Changement de saison (`roll_season`, appelé par la collecte) : dès la mi-décembre on
regarde chaque jour si le fichier de l'année suivante existe ; quand il apparaît il est
téléchargé, et `load_config` en fait aussitôt la saison en cours. En janvier, le fichier de
la saison qui vient de finir est encore rafraîchi (ses dernières games arrivent en retard).

⚠️ Ce fichier est TRÈS téléchargé : Google impose un quota partagé ("Too many users...").
On gère ça proprement :
  - on écrit dans un .tmp puis on ne remplace la data que si le contenu est un vrai CSV ;
  - on essaie gdown, puis un fallback requests ;
  - si tout échoue (quota), on lève une erreur SANS abîmer la data locale (daily.py continue).

Usage :
    python -m src.update.download_data
"""
from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path

from src.ingest.load_oracle import OE_FILE, ROOT, SEASON_MIN_BYTES, is_season_file, load_config

# Fallback si absent de config.yaml (ID du 2026_LoL_esports_match_data_from_OraclesElixir.csv)
OE_2026_FILE_ID = "1hnpbrUpBMS1TZI7IovfpKeZfWJH1Aptm"
SHRINK_GUARD = 0.5     # un téléchargement 2 fois plus petit que le fichier local est refusé

# Dossier public d'Oracle's Elixir : un CSV par saison (ID Drive stable de chaque fichier).
OE_FOLDER_ID = "1gLSw0RLjBbtaNy0dgnGQDAZOHIgCe-HH"
OE_FILE_IDS = {
    2014: "12syQsRH2QnKrQZTQQ6G5zyVeTG2pAYvu", 2015: "1qyckLuw0-hJM8XqFhlV9l1xAbr3H78T_",
    2016: "1muyfpaIqk8_0BFkgLCWXDGNgWSXoPBwG", 2017: "11fx3nNjSYB0X8vKxLAbYOrS2Bu6avm9A",
    2018: "1GsNetJQOMx0QJ6_FN8M1kwGvU_GPPcPZ", 2019: "11eKtScnZcpfZcD3w3UrD7nnpfLHvj9_t",
    2020: "1dlSIczXShnv1vIfGNvBjgk-thMKA5j7d", 2021: "1fzwTTz77hcnYjOnO9ONeoPrkWCoOSecA",
    2022: "1EHmptHyzY8owv0BAcNKtkQpMwfkURwRy", 2023: "1XXk2LO0CsNADBB1LRGOV5rUpyZdEZ8s2",
    2024: "1IjIEhLc9n8eLKeY-yh_YigKVWbhgGBsN", 2025: "1v6LRphp2kYciU4SXp0PCjEMuev1bDejc",
    2026: OE_2026_FILE_ID,
}


def _looks_like_csv(path: Path, min_bytes: int = SEASON_MIN_BYTES) -> bool:
    """En-tête Oracle's Elixir et taille plausible. Un fichier de début de saison ne fait
    que quelques dizaines de Ko : le seuil vient du fichier qu'il remplace (`_download`)."""
    return is_season_file(path) and path.stat().st_size >= min_bytes


class EmptySeason(RuntimeError):
    """Le fichier de la saison existe chez Oracle's Elixir mais ne contient encore aucune
    game (en-tête seul) : cas normal entre la mi-décembre et le premier match de janvier."""


def _header_only(path: Path) -> bool:
    """Un CSV Oracle's Elixir réduit à sa ligne d'en-tête (ou à quelques lignes)."""
    try:
        if path.stat().st_size >= SEASON_MIN_BYTES:
            return False
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return "gameid" in f.readline().lower()
    except OSError:
        return False


# ------------------------------------------------------------ identifiants Drive
IDS_CACHE = ROOT / "data" / "raw" / "oracle_drive_ids.json"


def _known_ids() -> dict[int, str]:
    try:
        found = {int(k): v for k, v in json.loads(IDS_CACHE.read_text(encoding="utf-8")).items()}
    except (OSError, ValueError):
        found = {}
    return {**found, **OE_FILE_IDS}


def list_folder() -> dict[int, str]:
    """Saison -> ID Drive, lu dans le dossier public d'Oracle's Elixir (une requête légère)."""
    import gdown
    files = gdown.download_folder(id=OE_FOLDER_ID, skip_download=True, quiet=True) or []
    out = {}
    for f in files:
        name = Path(str(f.path)).name
        if name.endswith(OE_FILE.format(year="")) and name[:4].isdigit():
            out[int(name[:4])] = f.id
    if out:
        IDS_CACHE.parent.mkdir(parents=True, exist_ok=True)
        new = {**{k: v for k, v in _known_ids().items() if k not in OE_FILE_IDS},
               **{k: v for k, v in out.items() if k not in OE_FILE_IDS}}
        IDS_CACHE.write_text(json.dumps({str(k): v for k, v in sorted(new.items())}),
                             encoding="utf-8")
    return out


def drive_id(year: int, cfg: dict | None = None) -> str:
    """ID Drive du fichier d'une saison : configuration, liste connue, puis dossier public."""
    cfg = cfg or load_config()
    if year == cfg["scope"].get("config_year") and cfg["data"].get("oracle_drive_id"):
        return cfg["data"]["oracle_drive_id"]
    ids = _known_ids()
    if year not in ids:
        ids = {**ids, **list_folder()}
    if year not in ids:
        raise ValueError(f"Saison {year} absente du dossier Oracle's Elixir.")
    return ids[year]


def _try_gdown(file_id: str, tmp: Path) -> bool:
    try:
        import gdown
        gdown.download(f"https://drive.google.com/uc?id={file_id}", str(tmp), quiet=False)
        return tmp.exists()
    except Exception as exc:  # noqa: BLE001
        # gdown écrit dix lignes par refus : on garde la raison, le journal tourne en boucle
        lines = [ln.strip() for ln in str(exc).splitlines() if ln.strip()]
        reason = next((ln for ln in lines if "Too many users" in ln), lines[0] if lines else "?")
        print(f"[download] gdown KO : {reason}")
        return False


def _try_requests(file_id: str, tmp: Path) -> bool:
    """Fallback : endpoint usercontent (gère souvent les gros fichiers sans gdown)."""
    try:
        import requests
        url = "https://drive.usercontent.google.com/download"
        sess = requests.Session()
        r = sess.get(url, params={"id": file_id, "export": "download", "confirm": "t"},
                     stream=True, timeout=120)
        r.raise_for_status()
        if "text/html" in r.headers.get("Content-Type", ""):
            print("[download] requests KO : page HTML (quota/confirmation).")
            return False
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 16):
                if chunk:
                    f.write(chunk)
        return tmp.exists()
    except Exception as exc:  # noqa: BLE001
        print(f"[download] requests KO : {exc}")
        return False


def _google_key() -> str | None:
    """GOOGLE_API_KEY : variable d'environnement, puis fichier `google.key` (gitignoré)."""
    import os
    key = os.environ.get("GOOGLE_API_KEY")
    if key and key.strip():
        return key.strip()
    for p in (ROOT / "google.key", ROOT.parent / "google.key"):
        if p.exists() and p.read_text(encoding="utf-8").strip():
            return p.read_text(encoding="utf-8").strip()
    return None


def _try_api(file_id: str, tmp: Path) -> bool:
    """Secours quand le lien public est saturé (« Too many users… ») : l'API Google Drive,
    avec une clé gratuite, a son propre quota. Sans clé, cette voie est simplement ignorée."""
    key = _google_key()
    if not key:
        return False
    try:
        import requests
        r = requests.get(f"https://www.googleapis.com/drive/v3/files/{file_id}",
                         params={"alt": "media", "key": key}, stream=True, timeout=120)
        if r.status_code != 200:
            print(f"[download] API Drive KO : HTTP {r.status_code}")
            return False
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 16):
                if chunk:
                    f.write(chunk)
        return tmp.exists()
    except Exception as exc:  # noqa: BLE001
        print(f"[download] API Drive KO : {exc}")
        return False


def season_path(year: int, cfg: dict | None = None) -> Path:
    """Emplacement local du CSV d'une saison (même dossier que la saison en cours)."""
    cfg = cfg or load_config()
    return (ROOT / cfg["data"]["oracle_csv"]).with_name(OE_FILE.format(year=year))


def download_season(year: int, cfg: dict | None = None, force: bool = False) -> Path:
    """Télécharge le CSV d'une saison passée. Une saison terminée ne change plus : on ne
    la retélécharge pas si elle est déjà là (sauf `force`)."""
    out = season_path(year, cfg)
    if _looks_like_csv(out) and not force:
        return out
    return _download(drive_id(year, cfg), out)


def download_latest(cfg: dict | None = None) -> Path:
    """Fichier de la saison en cours (celle que `load_config` a retenue)."""
    cfg = cfg or load_config()
    out = ROOT / cfg["data"]["oracle_csv"]
    return _download(drive_id(int(cfg["scope"]["year"]), cfg), out)


def roll_season(today: dt.date | None = None) -> dict:
    """Changement de saison, sans jamais lever d'erreur (la collecte du jour continue).

    - De la mi-décembre jusqu'à la bascule : cherche le fichier de la saison suivante dans
      le dossier d'Oracle's Elixir et le télécharge dès qu'il existe. `load_config` en fait
      alors la saison en cours, l'ancienne passe dans l'historique.
    - En janvier, une fois la bascule faite : rafraîchit encore le fichier de la saison
      précédente (les games de fin décembre y sont ajoutées avec retard).

    Renvoie {"rolled": saison ou None, "note": texte pour le journal}.
    """
    today = today or dt.datetime.now(dt.timezone.utc).date()
    cfg = load_config()
    year = int(cfg["scope"]["year"])
    res = {"rolled": None, "note": ""}
    try:
        if today.year > year or (today.year == year and (today.month, today.day) >= (12, 15)):
            ids = list_folder()
            if year + 1 in ids:
                try:
                    _download(ids[year + 1], season_path(year + 1, cfg))
                    res.update(rolled=year + 1,
                               note=f" · saison {year + 1} publiée : bascule faite")
                except EmptySeason:
                    res["note"] = (f" · saison {year + 1} : fichier publié mais encore vide "
                                   "(aucune game jouée), bascule au premier match")
            else:
                res["note"] = f" · saison {year + 1} pas encore publiée"
        elif today.year == year and today.month == 1 and season_path(year - 1, cfg).exists():
            prev = season_path(year - 1, cfg)
            if time.time() - prev.stat().st_mtime > 20 * 3600:      # une fois par jour
                _download(drive_id(year - 1, cfg), prev)
                res["note"] = f" · fin de saison {year - 1} rafraîchie"
    except Exception as exc:  # noqa: BLE001 - jamais bloquant
        lines = [ln.strip() for ln in str(exc).splitlines() if ln.strip()]
        res["note"] = f" · changement de saison : à réessayer ({(lines or ['?'])[0][:120]})"
    return res


def _download(file_id: str, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    # Un fichier de saison ne fait que grossir : une réponse tronquée ne doit pas l'écraser.
    floor = int(SHRINK_GUARD * out.stat().st_size) if out.exists() else SEASON_MIN_BYTES
    floor = max(floor, SEASON_MIN_BYTES)

    print(f"[download] fichier {file_id} -> {out}")
    ok = empty = False
    for attempt in (_try_gdown, _try_requests, _try_api):
        if tmp.exists():
            tmp.unlink()                     # reste d'un essai précédent (page HTML d'erreur)
        if attempt(file_id, tmp) and _looks_like_csv(tmp, floor):
            ok = True
            break
        if not out.exists() and _header_only(tmp):
            empty = True                     # bien téléchargé, mais la saison n'a pas commencé
            break

    if ok and _looks_like_csv(tmp, floor):
        tmp.replace(out)
        print(f"[download] OK ({out.stat().st_size / 1e6:.1f} Mo)")
        return out

    if tmp.exists():
        tmp.unlink()
    if empty:
        raise EmptySeason("Fichier de saison encore vide chez Oracle's Elixir (en-tête seul).")
    raise RuntimeError(
        "Téléchargement impossible (quota Drive partagé ?). Data locale conservée. "
        f"Réessaie plus tard, ou télécharge à la main : https://drive.google.com/uc?id={file_id}"
    )


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Télécharge les CSV Oracle's Elixir")
    ap.add_argument("--seasons", type=int, nargs="*", metavar="ANNÉE",
                    help="saisons passées à récupérer (ex. --seasons 2024 2025) ; "
                         "sans cette option : la saison en cours")
    ap.add_argument("--force", action="store_true", help="retélécharge même si déjà présent")
    args = ap.parse_args()
    if not args.seasons:
        download_latest()
        return
    for year in args.seasons:
        try:
            path = download_season(year, force=args.force)
            print(f"[download] saison {year} : {path.name} ({path.stat().st_size / 1e6:.1f} Mo)")
        except Exception as exc:  # noqa: BLE001 - une saison bloquée n'empêche pas les autres
            print(f"[download] saison {year} : ÉCHEC ({exc})")


if __name__ == "__main__":
    main()
