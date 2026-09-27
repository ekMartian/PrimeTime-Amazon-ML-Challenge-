"""Unicode-aware normalization; never discard a record based on country."""
import re
import unicodedata

from .transliterate import transliterate

LEGAL = set("inc incorporated corp corporation llc llp lp pc pllc plc ltd limited pvt private co company opc p the"
            " sarl sas sasu sa eurl snc sci"                      # French legal forms
            " praivet pra li limitad".split())                  # Hindi legal words after transliteration
TITLES = {"mr", "mrs", "ms", "dr", "smt", "prof", "shrimati", "kumari"}
# "Private Limited" as written in Indian scripts; their transliterations join LEGAL at import time.
LEGAL_NATIVE = ["प्राइवेट लिमिटेड", "प्रा. लि.", "பிரைவேட் லிமிடெட்", "ప్రైవేట్ లిమిటెడ్", "ಪ್ರೈವೇಟ್ ಲಿಮಿಟೆಡ್",
                "પ્રાઇવેટ લિમિટેડ", "প্রাইভেট লিমিটেড", "ପ୍ରାଇଭେଟ୍ ଲିମିଟେଡ୍", "ਪ੍ਰਾਈਵੇਟ ਲਿਮਿਟੇਡ", "ਲਿਮਟਿਡ",
                "ਪ੍ਰਾ. ਲਿ.", "പ്രൈവറ്റ് ലിമിറ്റഡ്", "லிமிடெட்", "ಲಿಮಿಟೆಡ್", "லிமிடட்"]
LEET = str.maketrans("01345786", "oleastbg")   # digits standing in for letters: C1assic, IN5URE, F0rtune
NAME_JUNK = {"com", "www", "http", "https", "id"}
ADDRESS_NULL = {"null", "na", "none", "nil", "nan"}
ADDRESS = {"rd": "road", "st": "street", "ave": "avenue", "blvd": "boulevard",
           "dr": "drive", "ln": "lane", "ste": "suite", "hwy": "highway",
           "sec": "sector", "nr": "near", "opp": "opposite", "bldg": "building",
           "apt": "apartment", "fl": "floor", "flr": "floor", "pl": "place"}
# Spellings of the same honorific; only whole-token matches are rewritten.
VARIANTS = {"shri": "sri", "shree": "sri", "sree": "sri", "shre": "sri", "shrii": "sri"}
# Map common spellings of a country to one value so blocking keys agree across sources.
COUNTRY = {"in": "india", "ind": "india", "bharat": "india", "usa": "us", "u s": "us", "u s a": "us",
           "united states": "us", "united states of america": "us", "america": "us",
           "fr": "france", "fra": "france", "république française": "france", "republique francaise": "france"}

US_STATES = {
    "al": "alabama", "ak": "alaska", "az": "arizona", "ar": "arkansas", "ca": "california", "co": "colorado",
    "ct": "connecticut", "de": "delaware", "fl": "florida", "ga": "georgia", "hi": "hawaii", "id": "idaho",
    "il": "illinois", "in": "indiana", "ia": "iowa", "ks": "kansas", "ky": "kentucky", "la": "louisiana",
    "me": "maine", "md": "maryland", "ma": "massachusetts", "mi": "michigan", "mn": "minnesota",
    "ms": "mississippi", "mo": "missouri", "mt": "montana", "ne": "nebraska", "nv": "nevada",
    "nh": "new hampshire", "nj": "new jersey", "nm": "new mexico", "ny": "new york", "nc": "north carolina",
    "nd": "north dakota", "oh": "ohio", "ok": "oklahoma", "or": "oregon", "pa": "pennsylvania",
    "ri": "rhode island", "sc": "south carolina", "sd": "south dakota", "tn": "tennessee", "tx": "texas",
    "ut": "utah", "vt": "vermont", "va": "virginia", "wa": "washington", "wv": "west virginia",
    "wi": "wisconsin", "wy": "wyoming", "dc": "district of columbia",
}
IN_STATES = {
    "mh": "maharashtra", "up": "uttar pradesh", "tn": "tamil nadu", "ka": "karnataka", "gj": "gujarat",
    "ap": "andhra pradesh", "dl": "delhi", "wb": "west bengal", "rj": "rajasthan", "mp": "madhya pradesh",
    "hr": "haryana", "pb": "punjab", "kl": "kerala", "ts": "telangana", "tg": "telangana", "od": "odisha",
    "br": "bihar", "jh": "jharkhand", "cg": "chhattisgarh", "uk": "uttarakhand", "hp": "himachal pradesh",
    "jk": "jammu and kashmir", "orissa": "odisha", "nct of delhi": "delhi", "new delhi": "delhi",
}
# State names as written in Indian scripts; transliterated at import time (see below).
IN_STATES_NATIVE = {
    "महाराष्ट्र": "maharashtra", "उत्तर प्रदेश": "uttar pradesh", "दिल्ली": "delhi", "कर्नाटक": "karnataka",
    "तमिलनाडु": "tamil nadu", "तमिल नाडु": "tamil nadu", "गुजरात": "gujarat", "राजस्थान": "rajasthan",
    "मध्य प्रदेश": "madhya pradesh", "पश्चिम बंगाल": "west bengal", "बिहार": "bihar", "पंजाब": "punjab",
    "हरियाणा": "haryana", "केरल": "kerala", "तेलंगाना": "telangana", "आंध्र प्रदेश": "andhra pradesh",
    "ओडिशा": "odisha", "झारखंड": "jharkhand", "छत्तीसगढ़": "chhattisgarh", "उत्तराखंड": "uttarakhand",
    "हिमाचल प्रदेश": "himachal pradesh", "असम": "assam", "गोवा": "goa",
    "தமிழ்நாடு": "tamil nadu", "తెలంగాణ": "telangana", "ఆంధ్ర ప్రదేశ్": "andhra pradesh",
    "ಕರ್ನಾಟಕ": "karnataka", "ગુજરાત": "gujarat", "পশ্চিমবঙ্গ": "west bengal", "ਪੰਜਾਬ": "punjab",
    "കേരളം": "kerala", "ଓଡ଼ିଶା": "odisha",
}
CITIES = {"bombay": "mumbai", "madras": "chennai", "calcutta": "kolkata", "bangalore": "bengaluru",
          "gurgaon": "gurugram", "poona": "pune", "baroda": "vadodara", "trivandrum": "thiruvananthapuram",
          "mysore": "mysuru", "cochin": "kochi", "pondicherry": "puducherry", "benares": "varanasi",
          "banaras": "varanasi", "allahabad": "prayagraj", "calicut": "kozhikode", "mangalore": "mangaluru",
          "belgaum": "belagavi", "simla": "shimla", "vizag": "visakhapatnam", "ahmadabad": "ahmedabad"}


def normalize(value):
    text = transliterate(unicodedata.normalize("NFKC", value or ""))
    text = text.casefold().replace("&", " and ")
    kept, prev = [], ""
    for c in unicodedata.normalize("NFKD", text):
        cat = unicodedata.category(c)
        if cat[0] == "M" and prev.isascii() and prev.isalpha():
            continue                        # accent on a Latin letter: é -> e
        # Keep other combining marks: removing them corrupts names in non-Latin scripts.
        kept.append(c if cat[0] in "LNM" else " ")
        if cat[0] != "M":
            prev = c
    return " ".join(unicodedata.normalize("NFC", "".join(kept)).split())


def clean_tokens(tokens):
    """Join runs of single letters (m g -> mg, l l c -> llc) and strip leading zeros from numbers."""
    out, run = [], ""
    for t in tokens:
        if len(t) == 1 and t.isalpha():
            run += t
            continue
        if run:
            out.append(run); run = ""
        out.append(t.lstrip("0") or "0" if t.isdigit() else t)
    if run:
        out.append(run)
    return out


STREET_TYPES = set("""road street avenue lane drive court way place boulevard highway circle terrace parkway
trail square marg path rue chemin allee quai impasse bd""".split())
UNIT_MARKERS = {"unit", "apt", "apartment", "suite", "flat", "office", "room", "rm", "pmb", "box"}
# House numbers: 540, 31b, 121/b, 4/300-5, w-242, 1228-1232; not ordinals (50th, 2nd) or units.
HOUSE_RE = re.compile(r"(?<![a-z0-9])(?:[a-z]-?)?\d+(?!st\b|nd\b|rd\b|th\b)[a-z]?(?:[-/]\d+[a-z]?)*(?![a-z0-9])")
UNIT_WORDS = r"\b(?:unit|apt|apartment|suite|flat|office|room|rm|pmb|box)\b"
AFTER_UNIT_RE = re.compile(UNIT_WORDS + r"\W*(?:no\b\W*|number\b\W*)?$")
UNIT_RE = re.compile(r"(?:" + UNIT_WORDS + r"\W*)+(?:no\b\W*|number\b\W*)?([a-z]?-?\d+[a-z0-9-]*|[a-z]{1,2}\d*)\b")
GENERIC_PLACE = {"floor", "sector", "colony", "city", "near", "opposite", "block", "phase", "tower", "building",
                 "district", "town", "township", "village", "area", "main", "cross", "north", "south", "east", "west"}
BEFORE_FLOOR_RE = re.compile(r"^\W*(?:floor|flr)\b")


def _strip_zeros(text):
    return re.sub(r"(?<!\d)0+(?=\d)", "", text)


def _lite(text):
    """NFKC + transliteration + casefold, punctuation kept (for number patterns)."""
    return transliterate(unicodedata.normalize("NFKC", text or "")).casefold()


def address_parts(raw, country):
    """Parse an address into components. State codes count only at the end of a comma-separated
    component (Miami FL 33101, ", ME,"), so "Fl 3" stays floor and "Co Rd" stays county road.
    Returns the flat normalized address plus state, postcode, house, units, street, locality."""
    codes, names = STATE_CODES.get(country, {}), STATE_NAME_PHRASES.get(country, {})
    comps = [c for c in re.split(r"[,;|\n]", raw or "") if c.strip()]
    flat, parsed, states = [], [], []
    postcode, units = "", set()
    for comp in comps:
        tokens = clean_tokens(normalize(comp).split())
        tail = len(tokens) - 1
        if tokens and tokens[-1].isdigit() and len(tokens) >= 2:
            tail = len(tokens) - 2
        # A code counts only where a state goes: not in a street line that starts with a house
        # number ("2156 Hierarch Ct" is a court; "Miami FL 33101" and ", ME," are states).
        street_line = bool(tokens) and any(c.isdigit() for c in tokens[0]) and tail > 0
        code_state = codes.get(tokens[tail]) if tokens and tail >= 0 and not street_line else None
        out = []
        for i, t in enumerate(tokens):
            if code_state and i == tail:
                out.extend(code_state.split()); states.append(code_state)
                continue
            t = "court" if t == "ct" else ADDRESS.get(t, t)
            if t not in ADDRESS_NULL:
                out.append(t)
        out, found = canonical_places(out, names)
        states.extend(found)
        lite = _lite(comp)
        digits = re.findall(r"(?<!\d)\d{5,6}(?!\d)", lite)
        has_street = any(t in STREET_TYPES for t in out)
        if not postcode:
            six = [d for d in digits if len(d) == 6]
            if six and country != "us":
                postcode = six[0]
            elif digits and not has_street and len(digits[0]) == 5 and country != "india":
                postcode = digits[0]
        for m in UNIT_RE.finditer(lite):
            units.add(_strip_zeros(m.group(1)))
        for m in re.finditer(r"\b([0-9ivx]+)(?:st|nd|rd|th)?\s*(?:floor|flr)\b", lite):
            units.add("floor" + _strip_zeros(m.group(1)))
        for m in re.finditer(r"\b(?:floor|flr|fl)\.?\s*(\d{1,3})\b", lite):
            units.add("floor" + _strip_zeros(m.group(1)))
        flat.extend(out)
        parsed.append((lite, out, has_street, {w for st in found + ([code_state] if code_state else []) for w in st.split()}))
    house = ""
    for lite, _, _, _ in sorted(parsed, key=lambda item: not item[2]):   # street components first
        for m in HOUSE_RE.finditer(lite):
            value = _strip_zeros(m.group(0))
            if AFTER_UNIT_RE.search(lite[:m.start()]) or BEFORE_FLOOR_RE.match(lite[m.end():]):
                continue
            if value == postcode or re.fullmatch(r"[a-z]", value):
                continue
            house = value
            break
        if house:
            break
    street, locality = set(), set()
    for lite, out, has_street, state_words in parsed:
        words = {t for t in out if t.isalpha() and len(t) >= 2 and t not in STREET_TYPES and t not in UNIT_MARKERS
                 and t not in state_words and t not in ("no", "number", "plot", "door", "po", "floor")}
        if has_street:
            street.update(words)            # "Main", "West", "MG" are real street names
        else:
            locality.update(t for t in words if len(t) >= 3 and t not in GENERIC_PLACE)
    main = re.search(r"\d+", house)
    return {"address": " ".join(flat), "state": states[0] if states else "", "postcode": postcode,
            "house": house, "house_main": main.group(0) if main else "", "units": sorted(units),
            "street": sorted(street), "locality": sorted(locality)}


def canonical_places(tokens, table):
    """Rewrite full/native state names and renamed cities to one spelling; report states found.
    Longest phrases first, so "west virginia" is never read as "virginia"."""
    table = {**table, **CITY_PHRASES}
    out, found, i = [], [], 0
    while i < len(tokens):
        for size in (3, 2, 1):
            phrase = " ".join(tokens[i:i + size])
            if len(tokens) - i >= size and phrase in table:
                out.extend(table[phrase].split()); i += size
                if table[phrase] in STATE_NAMES:
                    found.append(table[phrase])
                break
        else:
            out.append(tokens[i]); i += 1
    return out, found


TU = re.compile(r"tu(?=[rna])")


def skeleton(token):
    """Consonant skeleton of a Latin token, so spelling and transliteration variants agree
    (krishna/krisna, laxmi/lakshmi, construction/kanstrakshan, agarwal/agraval).
    Non-Latin or alphanumeric tokens are returned unchanged."""
    if any(c.isalpha() for c in token) and "0" in token:
        token = token.replace("0", "o")     # F0rtune -> fortune
    if not (token.isascii() and token.isalpha()):
        return token
    if token.endswith("ng") and len(token) > 4:
        token = token[:-1]                  # consulting ~ kanasalatin (Indian scripts end in -n)
    token = token.replace("chch", "ch")     # doubled consonant in transliteration (ச்ச)
    token = TU.sub("chu", token)            # nature, fortune, actual ~ nechar, forchun (not lotus)
    for old, new in (("tion", "shon"), ("tech", "tek"), ("ngh", "nh"), ("bh", "v"), ("ph", "f"), ("ck", "k"),
                     ("q", "k"), ("x", "ks"), ("z", "s"), ("nb", "mb"), ("np", "mp")):
        token = token.replace(old, new)
    chars = []
    for i, c in enumerate(token):
        nxt = token[i + 1] if i + 1 < len(token) else ""
        if c == "c":
            after = token[i + 2] if i + 2 < len(token) else ""
            if nxt == "h":
                c = "k" if after and after not in "aeiouy" else "c"   # technology ~ teknoloji
            else:
                c = "s" if nxt and nxt in "eiy" else "k"
        elif c == "g" and i > 0 and nxt and nxt in "eiy":
            c = "j"                         # management ~ mainejament
        elif c == "j" and i > 0 and not nxt:
            c = "s"                         # final Hindi ज often renders an English -s/-z
        chars.append(c)
    token = "".join(chars)
    first = "a" if token[0] in "aeiou" else token[0]   # initial vowels vary: electricals/ilektrikals
    kept = first + "".join(c for c in token[1:] if c not in "aeiouhywv")   # v ~ w (agarwal/agraval)
    return "".join(c for i, c in enumerate(kept) if i == 0 or c != kept[i - 1])


def unleet(token):
    letters = sum(c.isalpha() for c in token)
    if letters >= 3 and letters > sum(c.isdigit() for c in token) > 0:
        token = token.translate(LEET)       # C1assic, IN5URE; but 3M, B2B stay as they are
    if token.startswith("ln") and len(token) > 3:
        token = "in" + token[2:]            # lnfocom, lndo: a lowercase l typed for a capital I
    return token


COARSE = str.maketrans("bdgcq", "ptksk")


def coarse(skel):
    """Coarser sound code: voiced = voiceless (Tamil writes no difference), c = s.
    Used for one extra key and feature, so the main skeleton stays precise."""
    out = skel.translate(COARSE)
    return "".join(c for i, c in enumerate(out) if i == 0 or c != out[i - 1])


def name_tokens(raw):
    tokens = clean_tokens([VARIANTS.get(t, t) for t in normalize(raw).split()])
    tokens = [unleet(t) for t in tokens]
    if len(tokens) == 1 and len(tokens[0]) >= 12 and tokens[0].endswith("com"):
        tokens = [tokens[0][:-3]]           # INTERNATIONALTITANPRODUCERCOM
    kept = [t for t in tokens if t not in TITLES and t not in NAME_JUNK and not t.isdigit()]
    return kept or tokens


def prepare(row):
    country = normalize(row["country"])
    country = COUNTRY.get(country, country)
    tokens = name_tokens(row["business_name"])
    name = " ".join(tokens)
    core = " ".join(t for t in tokens if t not in LEGAL) or name
    parts = address_parts(row["business_address"], country)
    return {"entity_id": row["entity_id"], "country": country,
            "name_min": " ".join(clean_tokens(normalize(row["business_name"]).split())),
            "name": name, "core": core, "skel": " ".join(skeleton(t) for t in core.split()),
            "coarse": " ".join(coarse(skeleton(t)) for t in core.split()), **parts}


def _phrases(mapping):
    return {" ".join(clean_tokens(normalize(k).split())): v for k, v in mapping.items()}


# Lookup tables keyed on normalized text, so native-script names match after transliteration.
# Two-letter codes are kept apart: they only count at the end of an address component.
_IN_NAMES = {k: v for k, v in IN_STATES.items() if len(k) > 2}
STATE_CODES = {"us": {k: v for k, v in US_STATES.items()},
               "india": {k: v for k, v in IN_STATES.items() if len(k) == 2}}
STATE_NAME_PHRASES = {"us": _phrases({v: v for v in US_STATES.values()}),
                      "india": _phrases({**_IN_NAMES, **{v: v for v in IN_STATES.values()}, **IN_STATES_NATIVE})}
STATE_PHRASES = {c: {**STATE_CODES[c], **STATE_NAME_PHRASES[c]} for c in STATE_CODES}
CITY_PHRASES = _phrases(CITIES)
STATE_NAMES = {name for table in STATE_PHRASES.values() for name in table.values()}
STATE_WORDS = {w for name in STATE_NAMES for w in name.split()}
LEGAL |= {t for phrase in LEGAL_NATIVE for t in normalize(phrase).split()}
