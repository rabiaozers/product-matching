import numpy as np

from codes import codes, compatible, conflict, conflict_any
from matchers import CodeRuleMatcher, TfidfMatcher
from search import CatalogSearch, tfidf_vectors


def test_codes_are_normalised_and_units_are_not_codes():
    assert codes("panasonic kx-tg9332s dect 6.0 cordless phone") == {"kxtg9332s"}
    assert codes("logitech v220 mouse 910-000153") == {"v220", "910000153"}
    assert codes("sony 52 ' 1080p 120gb 5.8 ghz 18-70mm 4x zoom 2009") == set()   # units, sizes, a year
    assert codes("sony dvp-ns700h / b dvd player") == {"dvpns700h"}


def test_compatible_codes_contain_each_other():
    assert compatible("coolpixp6000bk", "p6000")
    assert compatible("kxtg9332s", "kxtg9332s")
    assert not compatible("nnsd797s", "nnsd767s")


def test_one_digit_difference_is_a_conflict():
    assert conflict_any("panasonic nnsd797s microwave", "panasonic nn-sd767s microwave")
    assert conflict("panasonic nnsd797s microwave", "panasonic nn-sd767s microwave")


def test_same_product_written_differently_is_not_a_conflict():
    assert not conflict_any("nikon coolpix digital camera coolpixp6000bk", "nikon coolpix p6000 13 megapixels")
    assert not conflict_any("logitech v220 cordless mouse 910000153", "logitech v220 mouse 910-000153")


def test_titles_without_codes_never_conflict():
    assert not conflict_any("lg 5.0 cu.ft . freestanding gas range", "lg freestanding gas range lrg30357bk")


def test_the_digit_rule_ignores_colour_letters_and_store_part_numbers():
    assert conflict_any("panasonic kxtg9332t", "panasonic kx-tg9332s") and not conflict("panasonic kxtg9332t", "panasonic kx-tg9332s")
    assert not conflict("logitech harmony 890 h890", "logitech harmony 890 966193-0403")


class Constant:
    def fit(self, names):
        return self

    def score(self, left, right):
        return np.full(len(left), 0.9)


def test_code_rule_matcher_vetoes_only_conflicts():
    matcher = CodeRuleMatcher(Constant())
    scores = matcher.score(["panasonic nnsd797s", "logitech v220 910000153"], ["panasonic nn-sd767s", "logitech v220 910-000153"])
    assert list(scores) == [0.0, 0.9]


def test_search_with_code_rule_moves_conflicting_products_back():
    catalog = ["panasonic nnsd767s microwave oven", "panasonic nnsd797s microwave oven stainless"]
    tfidf = TfidfMatcher().fit(catalog)
    query = "panasonic nnsd797s microwave oven"
    plain = CatalogSearch(tfidf_vectors(tfidf.vectorizer), catalog)
    ruled = CatalogSearch(tfidf_vectors(tfidf.vectorizer), catalog, code_rule=True)
    assert plain.search(query, k=2)[0][0] == 0          # the one-digit neighbour wins on characters
    assert ruled.search(query, k=2)[0][0] == 1          # the rule puts the matching code first
