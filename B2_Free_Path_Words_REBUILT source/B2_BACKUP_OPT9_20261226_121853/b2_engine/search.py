"""B2 free-path search: integrates Trie and Backtracking."""

from src.T3.word_search import _normalize_grid, _normalize_words

from .trie import Trie
from .backtracking import find_paths_with_trie


def search_free_paths(grid, words):
    """Return every valid free-path match for each target word."""

    letters = _normalize_grid(grid)
    targets = _normalize_words(words)

    result = {word: [] for word in targets}

    if not letters or not letters[0] or not targets:
        return result

    rows = len(letters)
    cols = len(letters[0])

    trie = Trie()

    for word in targets:
        if len(word) <= rows * cols:
            trie.insert(word)

    return find_paths_with_trie(letters, trie, result)
