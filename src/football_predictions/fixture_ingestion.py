"""Manual fixture ingestion: a user-maintained fixtures.csv.

Format (header required, case-insensitive aliases accepted):
    date,league,home,away[,time,ah_line]
e.g. 2026-12-20,E0,Arsenal,Chelsea

Team names are canonicalised against the trained teams for the league:
exact match -> explicit alias map -> accent/suffix-insensitive match ->
difflib suggestion (reported, not auto-applied unless unambiguous).
Unknown teams are kept (model falls back to default ratings) but reported.
"""

from __future__ import annotations

import difflib
import unicodedata
from pathlib import Path

import pandas as pd

from .config import LEAGUES

LEAGUE_ALIASES = {
    "epl": "E0", "premier league": "E0", "england premier league": "E0",
    "championship": "E1", "e1": "E1",
    "laliga": "SP1", "la liga": "SP1", "primera": "SP1", "spain": "SP1",
    "bundesliga": "D1", "germany": "D1",
    "seriea": "I1", "serie a": "I1", "italy": "I1",
    "ligue1": "F1", "ligue 1": "F1", "france": "F1",
    "eredivisie": "N1", "netherlands": "N1",
    "belgium": "B1", "jupiler": "B1", "pro league": "B1",
    "primeira liga": "P1", "portugal": "P1", "primeira": "P1",
}

# Long-form / variant names -> football-data.co.uk short names.
TEAM_ALIASES = {
    "manchester city": "Man City", "man city": "Man City",
    "tottenham hotspur": "Tottenham", "tottenham": "Tottenham",
    "wolverhampton wanderers": "Wolves", "wolverhampton": "Wolves",
    "nottingham forest": "Nott'm Forest",
    "brighton & hove albion": "Brighton", "brighton and hove albion": "Brighton",
    "west bromwich albion": "West Brom",
    "newcastle united": "Newcastle", "newcastle": "Newcastle",
    "west ham united": "West Ham", "west ham": "West Ham",
    "leeds united": "Leeds", "leeds": "Leeds",
    "sheffield united": "Sheffield United",
    "athletic bilbao": "Ath Bilbao", "athletic club": "Ath Bilbao", "a bilbao": "Ath Bilbao",
    "atletico madrid": "Ath Madrid", "atlético madrid": "Ath Madrid",
    "real sociedad": "Sociedad", "deportivo la coruna": "La Coruna",
    "deportivo la coruña": "La Coruna",
    "borussia dortmund": "Dortmund", "borussia mönchengladbach": "M'gladbach",
    "borussia monchengladbach": "M'gladbach", "eintracht frankfurt": "Ein Frankfurt",
    "bayer leverkusen": "Leverkusen", "fc bayern munchen": "Bayern Munich",
    "bayern munich": "Bayern Munich",
    "inter": "Inter", "internazionale": "Inter",
    "sporting cp": "Sporting", "sporting lisbon": "Sporting",
    "fc porto": "Porto", "sl benfica": "Benfica", "benfica": "Benfica",
    "ajax": "Ajax", "psv": "PSV Eindhoven", "feyenoord": "Feyenoord",
    # Guardian spellings observed on the fixtures pages.
    "nottm forest": "Nott'm Forest", "c palace": "Crystal Palace",
    "man utd": "Man United", "atletico": "Ath Madrid",
    "ac milan": "Milan", "celta vigo": "Celta", "real betis": "Betis",
    "paris saint-germain": "Paris SG", "psg": "Paris SG", "frankfurt": "Ein Frankfurt",
    "schalke": "Schalke 04", "cologne": "FC Koln", "bayern": "Bayern Munich",
    "preston north end": "Preston", "sheff utd": "Sheffield United", "sheff wed": "Sheffield Weds",
    "rayo vallecano": "Vallecano", "racing santander": "Santander",
    "afc bournemouth": "Bournemouth", "deportivo a coruna": "La Coruna",
    "spurs": "Tottenham", "espanyol": "Espanol",
    # FootyStats spellings for N1/P1/B1 (verified against football-data names).
    "az": "AZ Alkmaar", "fortuna sittard": "For Sittard", "nec": "Nijmegen",
    "pec zwolle": "Zwolle", "ado den haag": "Den Haag",
    "fc arouca": "Arouca", "cs maritimo": "Maritimo", "rio ave fc": "Rio Ave",
    "gd estoril praia": "Estoril", "cd nacional": "Nacional", "moreirense fc": "Moreirense",
    "vitoria guimaraes": "Guimaraes", "sporting braga": "Sp Braga", "sporting cp": "Sp Lisbon",
    "avs futebol": "AVS", "estrela amadora": "Estrela",
    "krc genk": "Genk", "oh leuven": "Oud-Heverlee Leuven", "kv kortrijk": "Kortrijk",
    "lommel united": "Lommel SK", "royal antwerp fc": "Antwerp", "zulte-waregem": "Waregem",
    "standard liege": "Standard", "rsc anderlecht": "Anderlecht",
    "sporting charleroi": "Charleroi", "kvc westerlo": "Westerlo", "kv mechelen": "Mechelen",
    "union saint-gilloise": "St. Gilloise", "kaa gent": "Gent", "sint-truiden": "St Truiden",
    # Odds API full-name variants (verified against football-data names).
    "ipswich town": "Ipswich", "coventry city": "Coventry", "manchester united": "Man United",
    "hull city": "Hull", "derby county": "Derby", "lincoln city": "Lincoln",
    "bristol rovers": "Bristol Rvs",  # NOT Bristol City (suffix-'rovers' stripping must not conflate them)
    "stoke city": "Stoke", "bolton wanderers": "Bolton", "queens park rangers": "QPR",
    "birmingham city": "Birmingham", "blackburn rovers": "Blackburn", "cardiff city": "Cardiff",
    "charlton athletic": "Charlton", "swansea city": "Swansea", "norwich city": "Norwich",
    "hamburger sv": "Hamburg", "fc schalke 04": "Schalke 04", "1. fc koln": "FC Koln",
    "sc paderborn": "Paderborn", "vfb stuttgart": "Stuttgart", "fsv mainz 05": "Mainz",
    "sc freiburg": "Freiburg", "tsg hoffenheim": "Hoffenheim",
    # Odds API variants for I1/SP1/F1/N1/P1/B1 (verified against football-data names).
    "as roma": "Roma", "inter milan": "Inter", "atalanta bc": "Atalanta",
    "real racing club de santander": "Santander", "ca osasuna": "Osasuna",
    "paris saint germain": "Paris SG", "rc lens": "Lens", "as monaco": "Monaco",
    "fc utrecht": "Utrecht", "fc zwolle": "Zwolle", "sc telstar": "Telstar",
    "nec nijmegen": "Nijmegen", "sc cambuur": "Cambuur",
    "academico de viseu": "Academico Viseu", "sporting lisbon": "Sp Lisbon",
    "vitoria sc": "Guimaraes", "cf estrela": "Estrela", "braga": "Sp Braga",
    "leuven": "Oud-Heverlee Leuven", "royal antwerp": "Antwerp",
    "sk beveren": "Waasland-Beveren", "cercle brugge ksv": "Cercle Brugge",
    "sv zulte-waregem": "Waregem", "sint truiden": "St Truiden",
    # Guardian/Odds spellings vs trained names (verified against league files).
    "agf": "Aarhus", "mjallby aif": "Mjallby", "red bull salzburg": "Salzburg",
    "burton albion": "Burton", "burton a": "Burton", "mk dons": "Milton Keynes Dons",
    "peterborough": "Peterboro", "peterborough united": "Peterboro",
    "sheffield wednesday": "Sheffield Weds", "plymouth argyle": "Plymouth",
    "jagiellonia bialystok": "Jagiellonia", "jagiellonia białystok": "Jagiellonia",
    "ofi": "OFI Crete", "olympiacos": "Olympiakos",
    "universitatea craiova": "Craiova", "pafos fc": "AE Pafos",
    # SofaScore pool spellings vs Guardian names (verified 2026-12-17):
    "borac": "FK Borac Banja Luka", "inter d'escaldes": "Inter Club d'Escaldes",
    "hajduk split": "HNK Hajduk Split", "red star belgrade": "FK Crvena zvezda",
    "fc kairat": "FC Kairat Almaty",
    # SofaScore player-data spellings vs football-data names (coverage audit
    # 2026-12-17: these drove F1/D1/B1 both-covered rates to 14-26%):
    "aj auxerre": "Auxerre", "clermont foot": "Clermont", "losc lille": "Lille",
    "ogc nice": "Nice", "olympique lyonnais": "Lyon",
    "olympique de marseille": "Marseille", "rc strasbourg": "Strasbourg",
    "stade brestois": "Brest", "stade rennais": "Rennes", "stade de reims": "Reims",
    "saint-etienne": "St Etienne",
    "1. fc heidenheim": "Heidenheim", "1. fc union berlin": "Union Berlin",
    "1. fsv mainz 05": "Mainz", "bayer 04 leverkusen": "Leverkusen",
    "borussia m'gladbach": "M'gladbach", "darmstadt 98": "Darmstadt",
    "fc st. pauli": "St Pauli", "vfl bochum 1848": "Bochum",
    "vfl wolfsburg": "Wolfsburg", "hamburger sv": "Hamburg",
    "club brugge kv": "Club Brugge", "fcv dender": "Dender",
    "k. beerschot v.a": "Beerschot VA", "kas eupen": "Eupen",
    "rc sporting charleroi": "Charleroi", "royale union saint-gilloise": "St. Gilloise",
    "sv zulte waregem": "Waregem", "sint-truidense vv": "St Truiden",
    "deportivo alaves": "Alaves", "real valladolid": "Valladolid",
    "ud las palmas": "Las Palmas",
}

HEADER_ALIASES = {
    "date": "date", "kickoff": "date", "kick_off": "date",
    "league": "league", "div": "league", "division": "league",
    "home": "home", "hometeam": "home", "home_team": "home", "team1": "home",
    "away": "away", "awayteam": "away", "away_team": "away", "team2": "away",
    "time": "time", "ah_line": "ah_line", "ahline": "ah_line", "handicap": "ah_line",
}


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(text.lower().replace("&", "and").split()).strip(" .")


def league_code(value: str) -> str:
    v = str(value).strip()
    if v.upper() in LEAGUES:
        return v.upper()
    key = _norm(v).replace(" ", "")
    if key in LEAGUE_ALIASES:
        return LEAGUE_ALIASES[key]
    key_spaced = _norm(v)
    if key_spaced in LEAGUE_ALIASES:
        return LEAGUE_ALIASES[key_spaced]
    for code, name in LEAGUES.items():
        if _norm(name) == key_spaced:
            return code
    raise ValueError(f"unknown league {value!r} (expected a div code like E0 or one of {sorted(LEAGUES.values())})")


def canonical_team(name: str, known_teams: set[str]) -> tuple[str, str, str | None]:
    """Returns (canonical_name, status, suggestion). status in exact/alias/unknown."""
    raw = str(name).strip()
    if raw in known_teams:
        return raw, "exact", None
    alias = TEAM_ALIASES.get(_norm(raw))
    if alias and alias in known_teams:
        return alias, "alias", None
    # Alias target may belong to a different league's short-name convention
    # (e.g. "Sheffield Weds" in E1 vs "Sheff Wed" in E2): fall through to
    # affix-insensitive matching instead of giving up here.
    # Reverse alias: raw may be the alias *target* while known teams use an
    # alias *key* (e.g. raw "Aarhus" vs known "AGF", raw "Sociedad" vs
    # known "Real Sociedad") — used when matching ledger names to results.
    known_by_norm = {_norm(t): t for t in known_teams}
    for alias_key, target in TEAM_ALIASES.items():
        if _norm(target) == _norm(raw) and _norm(alias_key) in known_by_norm:
            return known_by_norm[_norm(alias_key)], "alias", None
    # accent/case-insensitive match against known teams
    by_norm = {_norm(t): t for t in known_teams}
    if _norm(raw) in by_norm:
        return by_norm[_norm(raw)], "alias", None
    # affix-insensitive: strip FC/SC/SP/... prefixes and FC/City/Town/County/...
    # suffixes (repeatedly, e.g. "Stockport County FC"), unique match only.
    def strip_suffix(s: str) -> str:
        s = _norm(s)
        prefixes = ("fc ", "afc ", "sc ", "bk ", "fk ", "sk ", "ifk ", "cf ", "sp ", "sv ", "ac ", "as ", "us ")
        suffixes = (" fc", " afc", " cf", " sc", " united", " city", " town", " county",
                    " rovers", " athletic", " wanderers", " utd", " argyle", " albion")
        changed = True
        while changed:
            changed = False
            for pre in prefixes:
                if s.startswith(pre):
                    s = s[len(pre):]
                    changed = True
                    break
            for suf in suffixes:
                if s.endswith(suf):
                    s = s[: -len(suf)]
                    changed = True
                    break
        tokens = {"sheff": "sheffield", "wed": "wednesday", "weds": "wednesday"}
        return " ".join(tokens.get(tok, tok) for tok in s.split())

    stripped = {}
    for t in known_teams:
        stripped.setdefault(strip_suffix(t), []).append(t)
    cands = stripped.get(strip_suffix(raw), [])
    if len(cands) == 1:
        return cands[0], "alias", None
    # Suggestion pool: known names plus alias keys (so "Manchster City" -> "Man City").
    pool: dict[str, str] = {t: t for t in known_teams}
    for alias_key, target in TEAM_ALIASES.items():
        if target in known_teams:
            pool[alias_key] = target
    close = difflib.get_close_matches(_norm(raw), sorted(pool), n=1, cutoff=0.75)
    return raw, "unknown", (pool[close[0]] if close else None)


def load_fixtures_csv(path: Path) -> pd.DataFrame:
    """Parse + structurally validate a fixtures CSV. Returns date/league/home/away/time/ah_line."""
    if not path.exists():
        raise FileNotFoundError(f"fixtures file not found: {path} (create it or pass --file)")
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    rename = {}
    for col in raw.columns:
        key = HEADER_ALIASES.get(_norm(str(col)).replace(" ", "_"))
        if key:
            rename[col] = key
    df = raw.rename(columns=rename)
    missing = [c for c in ("date", "league", "home", "away") if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing required column(s) {missing}; "
                         f"expected header: date,league,home,away[,time,ah_line]")
    df = df[[c for c in ("date", "league", "home", "away", "time", "ah_line") if c in df.columns]].copy()
    df = df[(df["home"].str.strip() != "") & (df["away"].str.strip() != "")]
    if df.empty:
        raise ValueError(f"{path}: no fixture rows found")
    # ISO dates (2027-01-03) must not be day-first swapped; fall back to dd/mm/yyyy for the rest.
    parsed = pd.to_datetime(df["date"], format="ISO8601", errors="coerce")
    rest = parsed.isna()
    if rest.any():
        parsed.loc[rest] = pd.to_datetime(df.loc[rest, "date"], format="mixed", dayfirst=True, errors="coerce")
    if parsed.isna().any():
        bad = df.loc[parsed.isna(), "date"].tolist()[:5]
        raise ValueError(f"{path}: unparseable date value(s): {bad}")
    df["date"] = parsed
    if "time" not in df.columns:
        df["time"] = ""
    if "ah_line" not in df.columns:
        df["ah_line"] = pd.NA
    df["ah_line"] = pd.to_numeric(df["ah_line"], errors="coerce")
    df["league"] = df["league"].map(league_code)
    df["home"] = df["home"].str.strip()
    df["away"] = df["away"].str.strip()
    return df.reset_index(drop=True)


def validate_fixtures(fixtures: pd.DataFrame,
                      known_by_league: dict[str, set[str]]) -> tuple[pd.DataFrame, list[str]]:
    """Canonicalise team names where a safe match exists; collect warnings for the rest.

    Successful aliases are summarised once per league (deduped by mapping)
    instead of one line per fixture, since fetcher names (Guardian /
    FootyStats) routinely differ from football-data names for most teams.
    Unknown teams still get an individual WARNING line.
    """
    out = fixtures.copy()
    issues: list[str] = []
    aliases: dict[str, list[tuple[str, str]]] = {}
    alias_seen: dict[str, set[tuple[str, str]]] = {}
    for i, r in out.iterrows():
        known = known_by_league.get(r["league"], set())
        if not known:
            issues.append(f"{r['date'].date()} {r['league']}: no trained teams known, names not validated")
            continue
        for side in ("home", "away"):
            canon, status, suggestion = canonical_team(r[side], known)
            if status == "alias" and canon != r[side]:
                key = (str(r[side]), str(canon))
                seen = alias_seen.setdefault(str(r["league"]), set())
                if key not in seen:
                    seen.add(key)
                    aliases.setdefault(str(r["league"]), []).append(key)
                out.loc[i, side] = canon
            elif status == "unknown":
                hint = f" (did you mean {suggestion!r}?)" if suggestion else ""
                issues.append(f"{r['date'].date()} {r['league']}: WARNING unknown {side} team {r[side]!r}{hint} "
                              f"— model will use default rating")
    for league in sorted(aliases):
        mappings = aliases[league]
        rendered = ", ".join(f"{raw!r} -> {canon!r}" for raw, canon in mappings)
        issues.append(f"{league}: {len(mappings)} team-name alias(es) applied: {rendered}")
    return out, issues
