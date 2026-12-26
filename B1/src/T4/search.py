from src.B1.alphabet import SUPPORTED
from src.T2.geometry import build_neighbor_map
from src.T3.word_search import search_exact
from time import perf_counter
import copy
import numpy as np


class T4WordSearchAdapter:

    def __init__(self):
        self.search_count = 0
        self.neighbor_cache = {}

    def get_neighbors(self, rows, cols):
        key = (rows, cols)
        if key not in self.neighbor_cache:
            self.neighbor_cache[key] = build_neighbor_map(rows, cols)
        return self.neighbor_cache[key]

    def search(self, matrix, words, stable=True):
        if not stable:
            raise ValueError('Unstable matrix')
        if not validate_search_matrix(matrix):
            raise ValueError('Invalid or incomplete matrix')
        matrix = np.asarray(matrix).copy()
        rows, cols = matrix.shape
        start = perf_counter()
        neighbors = self.get_neighbors(rows, cols)
        original_results = search_exact(matrix.tolist(), words, neighbors)
        results = []
        for result in original_results:
            matches = []
            for match in result.matches:
                cells = [[int(row), int(col)] for row, col in match.cells]
                matches.append({'cells': cells, 'start': cells[0], 'end': cells[-1]})
            results.append({
                'word': result.word,
                'found': bool(result.found),
                'status': 'exact' if result.found else 'not_found',
                'matches': matches
            })
        elapsed_ms = (perf_counter() - start) * 1000
        self.search_count += 1
        found_count = sum((item['found'] for item in results))
        return {
            'rows': rows,
            'cols': cols,
            'matrix': matrix.copy(),
            'total_words': len(results),
            'found_words': found_count,
            'missing_words': len(results) - found_count,
            'results': results,
            'processing_ms': elapsed_ms
        }


def validate_search_matrix(matrix):
    if matrix is None:
        return False
    matrix = np.asarray(matrix)
    if matrix.ndim != 2:
        return False
    rows, cols = matrix.shape
    if rows != cols or not 8 <= rows <= 16:
        return False
    return bool(np.isin(matrix, list(SUPPORTED)).all())


class T4SolutionCache:

    def __init__(self):
        self.key = None
        self.solution = None
        self.hits = 0
        self.misses = 0

    @staticmethod
    def make_key(matrix, words):
        matrix = np.asarray(matrix, dtype='U1')
        normalized_words = tuple(dict.fromkeys((word.strip().upper() for word in words if word.strip())))
        return (matrix.shape, tuple(matrix.ravel().tolist()), normalized_words)

    def get(self, matrix, words):
        if not validate_search_matrix(matrix):
            self.misses += 1
            return None
        key = self.make_key(matrix, words)
        if self.key == key and self.solution is not None:
            self.hits += 1
            return copy.deepcopy(self.solution)
        self.misses += 1
        return None

    def store(self, matrix, words, solution):
        if not validate_search_matrix(matrix):
            raise ValueError('Cannot cache invalid matrix')
        if not np.array_equal(matrix, solution['matrix']):
            raise ValueError('Solution matrix mismatch')
        self.key = self.make_key(matrix, words)
        self.solution = copy.deepcopy(solution)

    def invalidate(self):
        self.key = None
        self.solution = None


class T4ConditionalWordSearch:

    def __init__(self, words):
        self.words = tuple(words)
        self.adapter = T4WordSearchAdapter()
        self.cache = T4SolutionCache()
        self.active_session = None
        self.last_frame_id = -1
        self.current_solution = None
        self.search_requests = 0
        self.executed_searches = 0
        self.reused_solutions = 0
        self.rejected_results = 0
        self.skipped_searches = 0
        self.failed_searches = 0

    def start_session(self, session_id):
        self.active_session = session_id
        self.last_frame_id = -1
        self.current_solution = None

    def tracking_lost(self):
        self.active_session = None
        self.current_solution = None
        self.last_frame_id = -1

    def process(self, matrix, stable, should_search, session_id, frame_id):

        def response(status, solution=None, success=False):
            return {
                'status': status,
                'solution': copy.deepcopy(solution),
                'search_success': success,
                'session_id': session_id,
                'frame_id': frame_id
            }
        if self.active_session is None or session_id != self.active_session:
            self.rejected_results += 1
            return response('STALE_SESSION')
        if frame_id <= self.last_frame_id:
            self.rejected_results += 1
            return response('DUPLICATE_FRAME')
        self.last_frame_id = frame_id
        if not stable:
            self.rejected_results += 1
            return response('UNSTABLE_MATRIX')
        if not validate_search_matrix(matrix):
            self.rejected_results += 1
            return response('INCOMPLETE_MATRIX')
        if not should_search:
            self.skipped_searches += 1
            valid_solution = self.current_solution
            if valid_solution is not None:
                if not np.array_equal(valid_solution['matrix'], matrix):
                    valid_solution = None
            return response('SEARCH_SKIPPED', valid_solution)
        self.search_requests += 1
        cached = self.cache.get(matrix, self.words)
        if cached is not None:
            self.reused_solutions += 1
            self.current_solution = cached
            return response('CACHE_REUSED', cached, True)
        try:
            solution = self.adapter.search(matrix, self.words, stable=True)
            self.cache.store(matrix, self.words, solution)
            self.current_solution = solution
            self.executed_searches += 1
            return response('SEARCH_COMPLETED', solution, True)
        except Exception as error:
            self.failed_searches += 1
            self.current_solution = None
            result = response('SEARCH_FAILED')
            result['error'] = str(error)
            return result
