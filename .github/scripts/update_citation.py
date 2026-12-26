"""Add new contributors to the authors of CITATION.cff.

Contributors credited in the changelog come first, so co-authors who never
committed are included. GitHub contributors follow, bots excluded.
GitHub logins listed in the exclude file are never added.
"""

import argparse
import json
import os
import re
import urllib.request

import yaml

API = "https://api.github.com"
# One path segment only, so repository links (github.com/OGGM/oggm-vas) are skipped.
PERSON_LINK = re.compile(r"`([^`<]+?) <https?://github\.com/([\w-]+)/?>`_")


def merge_authors(authors: list[dict], contributors: list, exclude=()) -> list:
    """Append contributors missing from ``authors`` from their GitHub
    username.

    Existing entries are never changed or moved. This means author order
    is preserved. A login listed multiple times is only added once, and a
    login in ``exclude`` is never added.

    TODO: figure out how to handle habitational prefixes (van, van der
    etc.)

    Parameters
    ----------
    authors : list
        The ``authors`` of CITATION.cff.
    contributors : list
        GitHub login and name of each contributor.
    exclude : iterable of str
        GitHub logins never to add (case is ignored).

    Returns
    -------
    list of dict
        ``authors`` followed by one new entry per unknown username.
    """
    out = list(authors)
    known = {a.get("alias", "").lower() for a in authors}
    known |= {login.lower() for login in exclude}
    for login, name in contributors:
        if login.lower() in known:
            continue
        *given, family = (name or login).strip().rsplit(" ", 1)
        entry = {"given-names": given[0]} if given else {}
        out.append({**entry, "family-names": family, "alias": login})
        known.add(login.lower())
    return out


def changelog_contributors(text: str) -> list:
    """Get contributors credited in the changelog.

    Parameters
    ----------
    text : str
        The contents of ``docs/whats-new.rst``.

    Returns
    -------
    list
        GitHub username and name of each credited person.
    """
    return [(login, name.strip()) for name, login in PERSON_LINK.findall(text)]


def read_exclude(text: str) -> list:
    """Get the GitHub logins of the exclude file.

    One login per line. Everything after a ``#`` is a comment.
    """
    lines = (line.split("#", 1)[0].strip() for line in text.splitlines())
    return [line for line in lines if line]


def _get(url: str, token) -> dict:
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json"})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req) as r:
        return json.load(r)


def fetch_contributors(repo, token=None, skip=()):
    """GitHub user and profile names of human contributors.

    Profiles are only fetched for usernames not in ``skip``, which keeps
    an unauthenticated run within the API rate limit.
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
    parser.add_argument("--changelog", default="docs/whats-new.rst")
    parser.add_argument(
        "--exclude",
        default=os.path.join(os.path.dirname(__file__), "citation_exclude.txt"),
        help="file with the GitHub logins never to add",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print new logins, write nothing"
    )
    args = parser.parse_args()

    with open(args.file, encoding="utf-8") as f:
        cff = yaml.safe_load(f)
    with open(args.changelog, encoding="utf-8") as f:
        changelog = changelog_contributors(f.read())
    with open(args.exclude, encoding="utf-8") as f:
        exclude = read_exclude(f.read())
    # skip previously named or excluded contributors to avoid rate limit
    skip = [a["alias"] for a in cff["authors"] if "alias" in a]
    skip += [login for login, _ in changelog] + exclude
    contributors = changelog + fetch_contributors(
        args.repo, os.environ.get("GITHUB_TOKEN"), skip=skip
    )
    authors = merge_authors(cff["authors"], contributors, exclude=exclude)
    new = authors[len(cff["authors"]) :]

    for a in new:
        print(f"adding {a['alias']}:", a.get("given-names", ""), a["family-names"])
    if new and not args.dry_run:
        cff["authors"] = authors
        with open(args.file, "w", encoding="utf-8") as f:
            yaml.safe_dump(cff, f, sort_keys=False, allow_unicode=True)


if __name__ == "__main__":
    main()
