"""Trie data structure for B2 free-path word search."""


class TrieNode:
    """One node in the prefix tree."""

    __slots__ = ("children", "word")

    def __init__(self):
        self.children = {}
        self.word = None


class Trie:
    """Store target words and share their common prefixes."""

    def __init__(self):
        self.root = TrieNode()

    def insert(self, word):
        if not word:
            return

        node = self.root
        for letter in word:
            node = node.children.setdefault(letter, TrieNode())

        node.word = word
