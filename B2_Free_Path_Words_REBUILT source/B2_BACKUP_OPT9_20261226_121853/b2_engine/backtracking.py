"""DFS Backtracking for B2 free-path word search."""

from src.T2.geometry import build_neighbor_map


def find_paths_with_trie(letters, trie, result):
    """Find every valid path using 8-neighbor DFS and Trie pruning."""

    rows = len(letters)
    cols = len(letters[0])
    neighbors = build_neighbor_map(rows, cols)

    def backtrack(cell, node, path, visited):
        r, c = cell

        next_node = node.children.get(letters[r][c])

        # Trie pruning: stop if this prefix is invalid.
        if next_node is None:
            return

        path.append(cell)
        visited.add(cell)

        # Save every complete word path.
        if next_node.word is not None:
            result[next_node.word].append(tuple(path))

        # Explore all 8 neighbors without reusing cells.
        if next_node.children:
            for neighbor in neighbors[cell]:
                if neighbor not in visited:
                    backtrack(neighbor, next_node, path, visited)

        # Backtracking: restore state for other paths.
        visited.remove(cell)
        path.pop()

    for r in range(rows):
        for c in range(cols):
            if letters[r][c] in trie.root.children:
                backtrack((r, c), trie.root, [], set())

    return result
