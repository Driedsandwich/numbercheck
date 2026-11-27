import pytest

from numbercheck.extract import extract_claims


def one(text):
    cl = extract_claims(text)
    assert len(cl) == 1, cl
    return cl[0]


def test_years_unit():
    c = one("In 2020, life expectancy in Japan was 84.6 years.")
    assert (c.value, c.unit, c.scale, c.year, c.country_id) == (84.6, "years", None, 2020, "JP")
    assert c.metric == "life expectancy"


def test_billion_scale():
    c = one("China's population was about 1.4 billion in 2021.")
    assert c.value == 1.4 and c.scale == "billion" and c.scaled_value == pytest.approx(1.4e9)
    assert c.year == 2021 and c.country_id == "CN" and c.metric == "population"


def test_dollar_trillion():
    c = one("The U.S. GDP was $21.4 trillion in 2019.")
    assert c.unit == "usd" and c.scale == "trillion" and c.scaled_value == pytest.approx(21.4e12)
    assert c.country_id == "US"


@pytest.mark.parametrize("text,val,unit", [
    ("Unemployment in Spain was 14.4% in 2020.", 14.4, "percent"),
    ("Unemployment in Spain was 14.4 percent in 2020.", 14.4, "percent"),
    ("Internet users in Chile were 90 per cent in 2021.", 90.0, "percent"),
])
def test_percent(text, val, unit):
    c = one(text)
    assert c.value == val and c.unit == unit


@pytest.mark.parametrize("text,scaled", [
    ("Population of Chile was 19 million in 2020.", 19e6),
    ("Population of Chile was 19.5m in 2020.", 19.5e6),
    ("Population of Tuvalu was 11 thousand in 2020.", 11e3),
    ("Population of Tuvalu was 11,204 in 2020.", 11204.0),
    ("GDP of Peru was $2.5bn in 2020.", 2.5e9),
])
def test_scale_words_and_commas(text, scaled):
    assert one(text).scaled_value == pytest.approx(scaled)


def test_thousands_separator_not_a_year():
    c = one("Population of Fiji was 2,020 in 2020.")
    assert c.value == 2020.0 and c.year == 2020


def test_year_vs_value():
    c = one("In 2015, Kenya recorded fertility of 4.0 births per woman.")
    assert c.year == 2015 and c.value == 4.0 and c.unit == "births_per_woman"


def test_numbers_inside_metric_definition_are_not_the_value():
    c = one("In 2015, Niger had an under-5 mortality rate of 90.2 per 1,000 live births.")
    assert c.value == 90.2 and c.unit == "per_1000" and "under-5" in c.metric
    c = one("Adult literacy rate (ages 15 and above) in Mali reached 35.5%.")
    assert c.value == 35.5 and c.unit == "percent"


def test_no_year_gives_none():
    assert one("Kenya's latest life expectancy is 66 years.").year is None


def test_sentence_with_only_a_year_has_no_claim():
    assert extract_claims("In 2020 Japan held the Olympics.") == []


def test_no_numbers_no_claims():
    assert extract_claims("Japan is an island country.") == []


def test_llm_hook_used_and_falls_back():
    def good_llm(text):
        return [{"country": "Japan", "year": 2020, "metric": "life expectancy", "value": 84.6, "unit": "years"}]
    c = extract_claims("whatever", llm=good_llm)[0]
    assert c.country_id == "JP" and c.value == 84.6 and c.extra["source"] == "llm"

    def bad_llm(text):
        raise RuntimeError("no api key")
    assert extract_claims("In 2020, life expectancy in Japan was 84.6 years.", llm=bad_llm)[0].country_id == "JP"
