"""Unicode-aware normalization; never discard a record based on country."""
import unicodedata

LEGAL = set("inc incorporated corp corporation llc llp ltd limited pvt private co company opc p the".split())
ADDRESS = {"rd": "road", "st": "street", "ave": "avenue", "blvd": "boulevard",
           "dr": "drive", "ln": "lane", "ste": "suite", "hwy": "highway",
           "sec": "sector", "nr": "near", "opp": "opposite", "bldg": "building",
           "apt": "apartment", "fl": "floor", "flr": "floor"}
# Spellings of the same honorific; only whole-token matches are rewritten.
VARIANTS = {"shri": "sri", "shree": "sri", "sree": "sri", "shre": "sri", "shrii": "sri"}
# Map common spellings of a country to one value so blocking keys agree across sources.
COUNTRY = {"in": "india", "ind": "india", "bharat": "india", "usa": "us", "u s": "us", "u s a": "us",
           "united states": "us", "united states of america": "us", "america": "us",
           "fr": "france", "fra": "france", "république française": "france", "republique francaise": "france"}


def normalize(value):
    text = unicodedata.normalize("NFKC", value or "").casefold().replace("&", " and ")
    # Keep combining marks: removing them corrupts names in Indian scripts.
    return " ".join("".join(c if unicodedata.category(c)[0] in "LNM" else " "
                            for c in text).split())


def skeleton(token):
    """Consonant skeleton of a Latin token, so spelling variants (krishna/krisna, laxmi/lakshmi) agree.

    Non-Latin or alphanumeric tokens are returned unchanged."""
    if not (token.isascii() and token.isalpha()):
        return token
    token = token.replace("ph", "f").replace("ck", "k").replace("x", "ks").replace("z", "s")
    kept = token[0] + "".join(c for c in token[1:] if c not in "aeiouhyw")
    return "".join(c for i, c in enumerate(kept) if i == 0 or c != kept[i - 1])


def prepare(row):
    tokens = [VARIANTS.get(t, t) for t in normalize(row["business_name"]).split()]
    if tokens[:2] == ["m", "s"]:  # "M/s" (messrs) prefix on Indian business names
        tokens = tokens[2:]
    name = " ".join(tokens)
    core = " ".join(t for t in tokens if t not in LEGAL) or name
    address = " ".join(ADDRESS.get(t, t) for t in normalize(row["business_address"]).split())
    country = normalize(row["country"])
    return {"entity_id": row["entity_id"], "country": COUNTRY.get(country, country),
            "name": name, "core": core, "skel": " ".join(skeleton(t) for t in core.split()),
            "address": address}
