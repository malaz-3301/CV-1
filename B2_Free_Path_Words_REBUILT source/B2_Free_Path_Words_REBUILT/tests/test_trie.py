import unittest
from b2_engine.trie import Trie


class TrieTests(unittest.TestCase):

    def test_shared_prefix(self):
        trie = Trie()
        trie.insert("CAT")
        trie.insert("CAR")

        ca = trie.root.children["C"].children["A"]

        self.assertEqual(ca.children["T"].word, "CAT")
        self.assertEqual(ca.children["R"].word, "CAR")

    def test_prefix_not_complete_word(self):
        trie = Trie()
        trie.insert("CAMERA")

        node = trie.root.children["C"].children["A"]

        self.assertIsNone(node.word)

    def test_complete_word_and_longer_word(self):
        trie = Trie()
        trie.insert("CAR")
        trie.insert("CART")

        node = trie.root
        for letter in "CAR":
            node = node.children[letter]

        self.assertEqual(node.word, "CAR")
        self.assertEqual(node.children["T"].word, "CART")


if __name__ == "__main__":
    unittest.main()
