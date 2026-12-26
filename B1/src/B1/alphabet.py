"""Explicit supported alphabets; Arabic letters are stored in logical Unicode order."""
from string import ascii_uppercase

ARABIC = 'ابتثجحخدذرزسشصضطظعغفقكلمنهوي'
ENGLISH = ascii_uppercase
SUPPORTED = ENGLISH + ARABIC


def valid_word(word):
    return bool(word) and (all(c in ENGLISH for c in word.upper()) and word.isascii()
                           or all(c in ARABIC for c in word))


def language_of_words(words):
    words = tuple(words)
    if words and all(w and all(c in ARABIC for c in w) for w in words):
        return 'ar'
    if words and all(w and w.isascii() and all(c in ENGLISH for c in w.upper()) for w in words):
        return 'en'
    raise ValueError('Use only A-Z or the 28 isolated Arabic letters (one language per puzzle)')
