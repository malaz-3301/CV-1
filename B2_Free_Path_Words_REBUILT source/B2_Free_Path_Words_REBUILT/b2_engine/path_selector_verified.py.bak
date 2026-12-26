from .search import search_free_paths
from .t4_adapter import to_t5_solution


class B2PathSelector:
    def __init__(self, words):
        self.words = tuple(words)
        self.source = None
        self.display = None
        self.paths = {}
        self.selected = {}

    def prepare(self, solution):
        if solution is self.source:
            return self.display

        matrix = solution["matrix"]

        letters = [
            [None if str(letter) == "?" else str(letter)
             for letter in row]
            for row in matrix
        ]

        self.paths = search_free_paths(
            letters, self.words
        )

        self.source = solution
        return self.rebuild()

    def rebuild(self):
        if self.source is None:
            return None

        chosen = to_t5_solution(
            self.source["matrix"],
            self.paths,
            selected=self.selected
        )

        result = dict(self.source)
        result["results"] = chosen["results"]

        if result.get("partial", False):
            for item in result["results"]:
                if not item["found"]:
                    item["status"] = "pending"

            result["found_words"] = sum(
                item["found"]
                for item in result["results"]
            )

        self.display = result
        return result

    def advance(self):
        changed = []

        for word, paths in self.paths.items():
            count = len(paths)

            if count <= 1:
                continue

            current = self.selected.get(word, 0)
            current = (current + 1) % count

            self.selected[word] = current

            changed.append(
                f"{word}: {current + 1}/{count}"
            )

        if changed:
            self.rebuild()

        return changed
