"""Model codes: a deterministic check that the embedding models are bad at.

`nnsd797s` and `nnsd767s` are different microwaves, but to a sentence embedding (and even to TF-IDF)
the two titles are almost the same. This module pulls the model codes out of a title and says when
two titles have codes of the same family whose digits differ.

    codes("panasonic kx-tg9332s dect 6.0 cordless phone")  ->  {"kxtg9332s"}
    conflict("... nnsd797s", "... nn-sd767s")              ->  True   (same family, other digits)
    conflict("... kxtg9332t", "... kx-tg9332s")             ->  False  (only the colour letter differs)
    conflict("... coolpixp6000bk", "nikon coolpix p6000")   ->  False  (one contains the other)
    conflict("... harmony h890", "... 966193-0403")         ->  False  (model code vs. a store's part number)

Two stricter or looser versions were measured on the train and validation pairs (see codes_check.py):
"any code differs" also vetoed colour variants (`nnh965bk` vs `nnh965bf`), which the labels treat
inconsistently, and model codes against store part numbers, which are not comparable at all.
"""
import re

MIN_LENGTH = 4            # shorter tokens ("a3", "x5") are too ambiguous to be codes
MIN_DIGITS_ONLY = 6       # all-digit tokens count only when long: part numbers, not years or sizes

# Units and specs look like codes (letters + digits) but are not: "120gb", "5.8ghz", "1080p", "18-70mm".
UNIT = re.compile(r"^\d+(gb|mb|tb|kb|ghz|mhz|khz|hz|mm|cm|ft|lb|lbs|oz|mah|mp|hr|hrs|hour|hours|th|st|nd|rd"
                  r"|bit|ms|db|watt|watts|w|v|x|ch|in|inch|lux|cu|pc|pcs|pk|ppm|dpi|rpm|min|sec)$")
VIDEO = re.compile(r"^(480|576|720|1080|2160)[pi]$")
SEPARATORS = re.compile(r"[-/.]")


def codes(title):
    """The set of model-code-like tokens of a title, normalised: lowercase, without - / ."""
    found = set()
    for token in str(title).lower().split():
        token = SEPARATORS.sub("", token.strip("()[]{},;:'\"!?*+"))
        if len(token) < MIN_LENGTH or not any(c.isdigit() for c in token):
            continue
        if token.isdigit():
            if len(token) >= MIN_DIGITS_ONLY:
                found.add(token)
        elif token.isalnum() and not UNIT.match(token) and not VIDEO.match(token):
            found.add(token)
    return found


def compatible(a, b):
    """Two codes can name the same product if they are equal or one contains the other
    (stores add or drop prefixes and colour suffixes: `coolpixp6000bk` vs `p6000`)."""
    return a == b or a in b or b in a


FAMILY_PREFIX = 3        # codes of one family share their first characters: "ln52a550" / "ln52a650"


def digits(code):
    return "".join(c for c in code if c.isdigit())


def same_family(a, b):
    """Codes that start the same way are versions of one product line (`ln52a550`, `ln52a650`);
    a model code and a store's part number (`h890`, `9661930403`) are not."""
    return a[:FAMILY_PREFIX] == b[:FAMILY_PREFIX]


def conflict_any(left, right):
    """The strict version: both titles have codes and none on one side fits any on the other."""
    a, b = codes(left), codes(right)
    return bool(a) and bool(b) and not any(compatible(x, y) for x in a for y in b)


def conflict(left, right):
    """True when the titles have codes of the same family whose digits differ, and no code on one
    side fits a code on the other. Titles without codes never conflict: the rule has nothing to say."""
    a, b = codes(left), codes(right)
    if not a or not b or any(compatible(x, y) for x in a for y in b):
        return False
    return any(same_family(x, y) and digits(x) != digits(y) for x in a for y in b)
