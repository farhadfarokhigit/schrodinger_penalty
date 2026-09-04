"""
Stage 1 of 2: download every penalty kick from StatsBomb's open data.

REVISED. Same structure as the original, with additional fields retained.
The original kept only match_id, player, team, location, end_location,
outcome, and period. Everything below marked NEW is additional.

What this does:
  1. Fetches the list of all competitions/seasons StatsBomb has released.
  2. For each one, fetches its match list and collects every match_id,
     carrying the competition/season metadata with it.        [NEW]
  3. For each match, fetches the full event log and keeps only the shot
     events tagged as penalties (both in-game spot-kicks and shootouts).
  4. Saves the raw penalty records (still in StatsBomb's native coordinate
     units) to penalties_raw.json.

WHY THE ADDITIONAL FIELDS

  duration          Ball flight time in seconds, microsecond precision.
                    Combined with the geometric path length this gives the
                    horizontal ball speed per shot, which closes the
                    trajectory system exactly and removes the need to assume
                    a nominal speed when extrapolating intercepted shots to
                    the goal plane. On a 114-penalty sample the implied
                    speeds had mean 22.9 m/s, median 23.2, sd 5.5, with 90%
                    in 15-35 m/s and launch elevations of 3-42 degrees --
                    i.e. the field measures ball flight, not time to the
                    next event.

  body_part         Left Foot / Right Foot. The available proxy for kicker
                    footedness, which a reviewer asked to stratify on.

  technique         Shot technique, for the same stratification.

  statsbomb_xg      Lets the fitted density be compared against a standard
                    shot-quality baseline.

  competition_*     Needed for the sample composition table: number of
  season_*          competitions, seasons, and the men's/women's split.
  gender

  under_pressure    Present on some events; harmless to keep.
  event_id          StatsBomb event UUID, for traceability back to source.

Requirements: internet access to github.com / raw.githubusercontent.com.
No API key needed -- this is public data.

Expect roughly 3,900 matches to process in total across all competitions,
which took several minutes when we ran it. The script is deliberately
conservative (small thread pool, retries with backoff) to avoid hammering
GitHub's raw-content servers; do not increase max_workers much beyond 12
or you risk rate-limiting.

Run this once. Its output feeds into 03_clean_endpoints.py (Stage 2), which
does not need the network at all.
"""

import json
import time
import urllib.request
import concurrent.futures
import threading

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"


def fetch_json(url, retries=6, timeout=25):
    """GET a JSON file with exponential backoff on failure."""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except Exception:
            time.sleep(min(2 ** attempt, 20))
    return None


def get_all_competitions():
    comps = fetch_json(f"{BASE}/competitions.json")
    if comps is None:
        raise RuntimeError("Could not reach StatsBomb open-data on GitHub -- "
                           "check your internet connection / that github.com "
                           "and raw.githubusercontent.com are reachable.")
    print(f"found {len(comps)} competition-season entries")
    return comps


def get_all_matches(competitions):
    """NEW: returns {match_id: competition metadata} instead of a bare list."""
    matches = {}
    for c in competitions:
        url = f"{BASE}/matches/{c['competition_id']}/{c['season_id']}.json"
        data = fetch_json(url)
        if not data:
            print(f"  [skipped, unreachable] {c['competition_name']} {c['season_name']}")
            continue
        meta = {
            'competition_id':   c['competition_id'],
            'competition_name': c['competition_name'],
            'season_id':        c['season_id'],
            'season_name':      c['season_name'],
            'gender':           c.get('competition_gender'),
            'country':          c.get('country_name'),
        }
        for m in data:
            matches[m['match_id']] = meta
    print(f"total matches across all competitions: {len(matches)}")
    return matches


def extract_penalties_from_match(match_id, meta, results, errors, lock):
    """Fetch one match's events and keep only penalty shot events."""
    url = f"{BASE}/events/{match_id}.json"
    data = fetch_json(url)
    if data is None:
        with lock:
            errors.append(match_id)
        return

    penalties = []
    for ev in data:
        if ev.get('type', {}).get('name') == 'Shot':
            shot = ev.get('shot', {})
            if shot.get('type', {}).get('name') == 'Penalty':
                penalties.append({
                    'match_id': match_id,
                    'player': ev.get('player', {}).get('name'),
                    'team': ev.get('team', {}).get('name'),
                    'location': ev.get('location'),             # [x, y] at the spot
                    'end_location': shot.get('end_location'),   # [x, y, z]; x < 120 => intercepted
                    'outcome': shot.get('outcome', {}).get('name'),
                    'period': ev.get('period'),   # 1-4 = in-game/extra-time, 5 = shootout

                    # ---- NEW ----
                    'duration': ev.get('duration'),             # seconds of ball flight
                    'body_part': shot.get('body_part', {}).get('name'),
                    'technique': shot.get('technique', {}).get('name'),
                    'statsbomb_xg': shot.get('statsbomb_xg'),
                    'under_pressure': ev.get('under_pressure'),
                    'event_id': ev.get('id'),
                    'minute': ev.get('minute'),
                    'competition_id':   meta.get('competition_id'),
                    'competition_name': meta.get('competition_name'),
                    'season_id':        meta.get('season_id'),
                    'season_name':      meta.get('season_name'),
                    'gender':           meta.get('gender'),
                    'country':          meta.get('country'),
                })
    with lock:
        results.extend(penalties)


def get_all_penalties(matches, max_workers=12):
    lock = threading.Lock()
    results, errors = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(extract_penalties_from_match, mid, meta, results, errors, lock)
                   for mid, meta in matches.items()]
        done = 0
        for _ in concurrent.futures.as_completed(futures):
            done += 1
            if done % 200 == 0:
                print(f"  processed {done}/{len(matches)} matches, "
                      f"{len(results)} penalties found so far")
    print(f"finished: {len(results)} penalty kicks found, {len(errors)} matches "
          f"could not be fetched after retries")
    return results, errors


def report_composition(penalties):
    """NEW: prints the sample composition figures needed for the paper."""
    def n_unique(key):
        return len({p[key] for p in penalties if p.get(key) is not None})

    have_dur = sum(1 for p in penalties if p.get('duration'))
    print("\n--- sample composition ---")
    print(f"  penalties          {len(penalties)}")
    print(f"  competitions       {n_unique('competition_id')}")
    print(f"  seasons            {n_unique('season_id')}")
    print(f"  matches            {n_unique('match_id')}")
    print(f"  unique kickers     {n_unique('player')}")
    print(f"  with duration      {have_dur} ({100*have_dur/max(len(penalties),1):.1f}%)")

    for key in ('gender', 'body_part'):
        counts = {}
        for p in penalties:
            counts[p.get(key)] = counts.get(p.get(key), 0) + 1
        pretty = ", ".join(f"{k}: {v}" for k, v in sorted(
            counts.items(), key=lambda kv: -kv[1]))
        print(f"  {key:<18} {pretty}")

    shootout = sum(1 for p in penalties if p.get('period') == 5)
    print(f"  shootout / in-game {shootout} / {len(penalties) - shootout}")


if __name__ == '__main__':
    comps = get_all_competitions()
    matches = get_all_matches(comps)
    penalties, failed_matches = get_all_penalties(matches)

    with open('penalties_raw.json', 'w') as f:
        json.dump(penalties, f)
    print(f"\nsaved {len(penalties)} raw penalty records to penalties_raw.json")
    if failed_matches:
        print(f"note: {len(failed_matches)} matches failed after retries and were "
              f"skipped (transient network issues); re-run if you want to retry them")

    report_composition(penalties)
