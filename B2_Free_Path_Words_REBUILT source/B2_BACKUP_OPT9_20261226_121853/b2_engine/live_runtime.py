from b2_engine.t4_adapter import B2T4Adapter, to_t5_solution
from src.T4.runtime import T4StatefulRuntime


def create_b2_runtime(words):
    runtime = T4StatefulRuntime(words)
    adapter = B2T4Adapter(words)

    def on_stable_matrix(matrix, frame_id, session_id, output):
        paths = adapter.process(matrix, stable=True, session_id=session_id)
        solution = to_t5_solution(matrix, paths)

        # Only accept a complete B2 solution when at least one word is found.
        if any(item["found"] for item in solution["results"]):
            runtime.b2_candidate = {
                "session_id": session_id,
                "frame_id": frame_id,
                "solution": solution,
            }

    runtime.b2_on_stable_matrix = on_stable_matrix
    runtime.b2_candidate = None
    return runtime
