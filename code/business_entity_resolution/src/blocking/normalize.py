"""Unicode-aware normalization; never discard a record based on country."""
import unicodedata

LEGAL = set("inc incorporated corp corporation llc llp ltd limited pvt private co company".split())
ADDRESS = {"rd": "road", "st": "street", "ave": "avenue", "blvd": "boulevard",
           "dr": "drive", "ln": "lane", "ste": "suite", "hwy": "highway"}


def normalize(value):
    text = unicodedata.normalize("NFKC", value or "").casefold().replace("&", " and ")
    # Keep combining marks: removing them corrupts names in Indian scripts.
    return " ".join("".join(c if unicodedata.category(c)[0] in "LNM" else " "
                            for c in text).split())


def prepare(row):
    name = normalize(row["business_name"])
    core = " ".join(t for t in name.split() if t not in LEGAL) or name
    address = " ".join(ADDRESS.get(t, t) for t in normalize(row["business_address"]).split())
    return {"entity_id": row["entity_id"], "country": normalize(row["country"]),
            "name": name, "core": core, "address": address}
