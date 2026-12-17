"""Add new GitHub contributors to the authors of CITATION.cff."""

import argparse
import json
import os
import urllib.request

import yaml

API = "https://api.github.com"


def merge_authors(authors: list[dict], contributors: list) -> list:
    """Append contributors missing from ``authors`` from their GitHub
    username.

    Existing entries are never changed or moved. This means author order
    is preserved.

    TODO: figure out how to handle habitational prefixes (van, van der
    etc.)

    Parameters
    ----------
    authors : list
        The ``authors`` of CITATION.cff.
    contributors : list
        GitHub login and profile name of each contributor.

    Returns
    -------
    list of dict
        ``authors`` followed by one new entry per unknown username.
    """
    out = list(authors)
    known = {a.get("alias", "").lower() for a in authors}
    for login, name in contributors:
        if login.lower() in known:
            continue
        *given, family = (name or login).strip().rsplit(" ", 1)
        entry = {"given-names": given[0]} if given else {}
        out.append({**entry, "family-names": family, "alias": login})
    return out


def _get(url: str, token) -> dict:
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json"})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req) as r:
        return json.load(r)


def fetch_contributors(repo, token=None, skip=()):
    """GitHub user and profile names of human contributors.

    Profiles are only fetched for usernames not in ``skip``, which keeps an
    unauthenticated run within the API rate limit.
    """
    skip = {s.lower() for s in skip}
    out = []
    page = 1
    while users := _get(
        f"{API}/repos/{repo}/contributors?per_page=100&page={page}", token
    ):
        for u in users:
            if u["type"] == "Bot":
                continue
            login = u["login"]
            name = (
                None
                if login.lower() in skip
                else _get(f"{API}/users/{login}", token)["name"]
            )
            out.append((login, name))
        page += 1
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="OGGM/oggm")
    parser.add_argument("--file", default="CITATION.cff")
    parser.add_argument(
        "--dry-run", action="store_true", help="print new logins, write nothing"
    )
    args = parser.parse_args()

    with open(args.file, encoding="utf-8") as f:
        cff = yaml.safe_load(f)
    aliases = [a["alias"] for a in cff["authors"] if "alias" in a]
    contributors = fetch_contributors(
        args.repo, os.environ.get("GITHUB_TOKEN"), skip=aliases
    )
    authors = merge_authors(cff["authors"], contributors)
    new = authors[len(cff["authors"]) :]

    for a in new:
        print(f"adding {a['alias']}:", a.get("given-names", ""), a["family-names"])
    if new and not args.dry_run:
        cff["authors"] = authors
        with open(args.file, "w", encoding="utf-8") as f:
            yaml.safe_dump(cff, f, sort_keys=False, allow_unicode=True)


if __name__ == "__main__":
    main()
