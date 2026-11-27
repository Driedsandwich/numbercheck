import pytest

from numbercheck.extract import country_table


@pytest.mark.parametrize("text,cid", [
    ("The US economy", "US"), ("the U.S. economy", "US"), ("USA", "US"), ("United States of America", "US"),
    ("the UK", "GB"), ("Britain", "GB"), ("South Korea", "KR"), ("Russia", "RU"), ("Turkey", "TR"),
    ("Vietnam", "VN"), ("Ivory Coast", "CI"), ("Iran", "IR"), ("Egypt", "EG"), ("the Bahamas", "BS"),
    ("Czech Republic", "CZ"), ("Laos", "LA"), ("Hong Kong", "HK"), ("UAE", "AE"),
    ("North Korea", "KP"), ("DR Congo", "CD"), ("Republic of the Congo", "CG"),
    ("Japan's", "JP"),
])
def test_alias_resolves(text, cid):
    hits = country_table().find(text)
    assert hits and hits[0][2] == cid, hits


@pytest.mark.parametrize("text,cid", [
    ("Niger", "NE"), ("Nigeria", "NG"), ("Guinea", "GN"), ("Guinea-Bissau", "GW"), ("Equatorial Guinea", "GQ"),
    ("Papua New Guinea", "PG"), ("Dominica", "DM"), ("the Dominican Republic", "DO"),
    ("Sudan", "SD"), ("South Sudan", "SS"), ("Samoa", "WS"), ("American Samoa", "AS"),
])
def test_longest_match(text, cid):
    hits = country_table().find(text)
    assert len(hits) == 1 and hits[0][2] == cid, hits


def test_us_is_case_sensitive():
    assert country_table().find("Tell us about it") == []


def test_ambiguous_bare_names_not_mapped():
    assert country_table().find("Congo") == []
    assert country_table().find("Korea") == []


def test_unlisted_place_is_recognised_but_has_no_id():
    hits = country_table().find("Taiwan")
    assert hits and hits[0][2] is None and hits[0][3] == "Taiwan"


def test_aggregates_are_flagged_and_kept(real_ds):
    ents = real_ds.entities
    assert ents["1W"][2] and ents["EU"][2] and ents["XD"][2]          # World, EU, High income (no ISO3)
    assert not ents["ZA"][2] and not ents["XK"][2] and not ents["ZW"][2]  # real countries with 'Z/X' ids
    n_agg = sum(1 for v in ents.values() if v[2])
    assert (len(ents) - n_agg, n_agg) == (217, 49)
    assert country_table().find("the European Union")[0][2] == "EU"
