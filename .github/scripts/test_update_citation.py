from update_citation import changelog_contributors, merge_authors, read_exclude


def test_excluded_logins_are_never_added():
    out = merge_authors([], [("jdoe", "Jane Doe"), ("Typo-Bot", None)],
                        exclude=["typo-bot"])
    assert out == [{"given-names": "Jane", "family-names": "Doe", "alias": "jdoe"}]


def test_read_exclude_ignores_comments_and_blank_lines():
    text = "# header\n\njdoe   # typo fixes only\n  jsmith\n"
    assert read_exclude(text) == ["jdoe", "jsmith"]


def test_new_contributor_is_appended_with_split_name():
    authors = [{"given-names": "John", "family-names": "Smith", "alias": "jsmith"}]
    out = merge_authors(authors, [("jsmith", "John Smith"), ("jdoe", "Jane van Doe")])
    assert out == [
        {"given-names": "John", "family-names": "Smith", "alias": "jsmith"},
        {"given-names": "Jane van", "family-names": "Doe", "alias": "jdoe"},
    ]


def test_entries_without_alias_are_kept_in_place():
    authors = [
        {"given-names": "Richard", "family-names": "Roe"},
        {"given-names": "Mary", "family-names": "Major", "alias": "mmajor"},
    ]
    out = merge_authors(authors, [("mmajor", "Mary Major")])
    assert out == authors


def test_alias_match_ignores_case():
    authors = [{"given-names": "Jane", "family-names": "Doe", "alias": "JaneDoe"}]
    assert merge_authors(authors, [("janedoe", "Jane Doe")]) == authors


def test_single_word_or_missing_name_becomes_family_name():
    out = merge_authors([], [("jdoe-mononym", "Prince"), ("anon-user", None)])
    assert out == [
        {"family-names": "Prince", "alias": "jdoe-mononym"},
        {"family-names": "anon-user", "alias": "anon-user"},
    ]


def test_login_listed_twice_is_added_once():
    out = merge_authors([], [("jdoe", "Jane Doe"), ("JDoe", "Jane Doe")])
    assert out == [{"given-names": "Jane", "family-names": "Doe", "alias": "jdoe"}]


def test_changelog_contributors_reads_person_links_only():
    text = """
- New feature (:pull:`1`).
  By `Jane Doe <https://github.com/jdoe>`_ and
  `John Smith <http://github.com/jsmith/>`_
- See the `example repository <https://github.com/OGGM/some-repo>`_.
"""
    assert changelog_contributors(text) == [
        ("jdoe", "Jane Doe"),
        ("jsmith", "John Smith"),
    ]
