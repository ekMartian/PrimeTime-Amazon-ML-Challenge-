"""Rule-based phonetic transliteration of Indian scripts into Latin letters.

Devanagari is mapped with an explicit table. Bengali, Gurmukhi, Gujarati, Oriya,
Tamil, Telugu, Kannada and Malayalam share Devanagari's Unicode layout (each block
is offset by a multiple of 0x80), so their characters are shifted onto the
Devanagari table. The output is approximate ("ग्रीन" -> "grin", "कंस्ट्रक्शन" ->
"kanstrakshan"); the consonant skeleton in normalize.py absorbs most vowel and
spelling differences. Text without Indian-script characters is returned unchanged.
"""

CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng", "च": "ch", "छ": "chh", "ज": "j",
    "झ": "jh", "ञ": "ny", "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n", "त": "t",
    "थ": "th", "द": "d", "ध": "dh", "न": "n", "ऩ": "n", "प": "p", "फ": "ph", "ब": "b",
    "भ": "bh", "म": "m", "य": "y", "र": "r", "ऱ": "r", "ल": "l", "ळ": "l", "ऴ": "zh",
    "व": "v", "श": "sh", "ष": "sh", "स": "s", "ह": "h",
    "क़": "k", "ख़": "kh", "ग़": "g", "ज़": "z", "ड़": "r", "ढ़": "rh", "फ़": "f", "य़": "y",
}
NUKTA_FORMS = {"क": "k", "ख": "kh", "ग": "g", "ज": "z", "ड": "r", "ढ": "rh", "फ": "f", "य": "y"}
VOWELS = {
    "ऄ": "a", "अ": "a", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u", "ऋ": "ri", "ऌ": "li",
    "ऍ": "e", "ऎ": "e", "ए": "e", "ऐ": "ai", "ऑ": "o", "ऒ": "o", "ओ": "o", "औ": "au",
    "ॠ": "ri", "ॡ": "li",
}
MATRAS = {
    "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ri", "ॄ": "ri", "ॅ": "e", "ॆ": "e",
    "े": "e", "ै": "ai", "ॉ": "o", "ॊ": "o", "ो": "o", "ौ": "au", "ॢ": "li", "ॣ": "li", "ॏ": "au",
}
VIRAMA, NUKTA = "्", "़"
SIGNS = {"ँ": "n", "ं": "n", "ः": "h", "ॐ": "om", "।": " ", "॥": " ", "ऽ": ""}
DIGITS = {chr(0x966 + i): str(i) for i in range(10)}
# Letters outside the shared layout (Malayalam chillus, Bengali khanda ta, Gurmukhi tippi).
EXTRA = {"ൺ": "n", "ൻ": "n", "ർ": "r", "ൽ": "l", "ൾ": "l", "ൿ": "k", "ৎ": "t", "ੰ": "n", "ੱ": ""}
# Oriya, Tamil, Telugu, Kannada, Malayalam pronounce a word-final inherent vowel
# (తెలంగాణ = telangana); Hindi-belt scripts drop it (ग्रीन = grin, not grina).
FINAL_VOWEL_SPOKEN = range(0xB00, 0xD80)


def _to_devanagari(c):
    cp = ord(c)
    if 0x980 <= cp < 0xD80 and c not in EXTRA:
        return chr(0x900 + (cp - 0x980) % 0x80)
    return c


def has_indic(text):
    return any("ऀ" <= c < "඀" for c in text)


def transliterate(text):
    if not has_indic(text):
        return text
    text = text.replace("\u0d31\u0d4d\u0d31", "\u0d1f\u0d4d\u0d1f")   # Malayalam റ്റ is "tt"
    text = text.replace("\u0d7b\u0d4d\u0d31", "\u0d28\u0d4d\u0d1f")   # Malayalam ൻ്റ is "nt"
    text = text.replace("\u0d28\u0d4d\u0d31", "\u0d28\u0d4d\u0d1f")   # ... also written ന്റ
    text = text.replace("\u0b83\u0baa", "\u092b\u093c")   # Tamil ஃப is "f" (ஃபார்ச்சூன் = fortune)
    text = text.replace("\u0b83\u0b9c", "\u091c\u093c").replace("\u0b83", "")   # ஃஜ = z; other ஃ silent
    chars = [_to_devanagari(c) for c in text]
    origin = [ord(c) for c in text]
    out = []
    i, n = 0, len(chars)
    while i < n:
        c = chars[i]
        if c in CONSONANTS:
            nxt = chars[i + 1] if i + 1 < n else ""
            if nxt == NUKTA and c in NUKTA_FORMS:
                sound, i = NUKTA_FORMS[c], i + 1
                nxt = chars[i + 1] if i + 1 < n else ""
            else:
                sound = CONSONANTS[c]
            out.append(sound)
            if nxt == VIRAMA:
                i += 1                              # consonant cluster: no vowel
            elif nxt in MATRAS:
                out.append(MATRAS[nxt]); i += 1     # explicit vowel sign
            elif nxt and (nxt in CONSONANTS or nxt in VOWELS or SIGNS.get(nxt) == "n" or EXTRA.get(nxt) == "n"):
                out.append("a")                     # inherent vowel inside a word
            elif origin[i] in FINAL_VOWEL_SPOKEN:
                out.append("a")                     # word-final vowel is spoken in the south
            # otherwise word-final consonant: inherent vowel is silent (schwa deletion)
        elif c in VOWELS:
            out.append(VOWELS[c])
        elif c in MATRAS:
            out.append(MATRAS[c])
        elif c in SIGNS:
            out.append(SIGNS[c])
        elif c in DIGITS:
            out.append(DIGITS[c])
        elif c in EXTRA:
            out.append(EXTRA[c])
        elif c in (VIRAMA, NUKTA) or "ऀ" <= c < "ঀ":
            pass                                    # stray or unmapped Indic mark
        else:
            out.append(c)
        i += 1
    return "".join(out)
