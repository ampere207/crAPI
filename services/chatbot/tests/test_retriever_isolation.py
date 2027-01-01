"""Isolated security regression for the shared chat retriever.

The test executes the production function with an in-memory vector-store fake so
it can run without Chroma, an OpenAI key, or the chatbot dependency stack.
"""

import ast
import unittest
from pathlib import Path


SOURCE = Path(__file__).resolve().parents[1] / "src/chatbot/retrieverutils.py"
AGENT_SOURCE = Path(__file__).resolve().parents[1] / "src/chatbot/langgraph_agent.py"


def load_retriever_function(namespace):
    module = ast.parse(SOURCE.read_text())
    function = next(
        node for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == "get_retriever_tool"
    )
    isolated = ast.Module(body=[function], type_ignores=[])
    exec(compile(isolated, str(SOURCE), "exec"), namespace)
    return namespace["get_retriever_tool"]


class FakeVectorStore:
    def __init__(self):
        self.documents = [
            ("session-a", "alpha-only-marker"),
            ("session-b", "beta-only-marker"),
        ]

    def as_retriever(self, *, search_kwargs):
        session_id = search_kwargs["filter"]["session_id"]
        return [text for owner, text in self.documents if owner == session_id]


class RetrieverIsolationTest(unittest.TestCase):
    def setUp(self):
        store = FakeVectorStore()
        self.get_tool = load_retriever_function({
            "get_chroma_vectorstore": lambda api_key: store,
            "create_retriever_tool": lambda retriever, **kwargs: retriever,
        })

    def test_each_session_sees_only_its_own_documents(self):
        self.assertEqual(self.get_tool("synthetic-key", "session-a"), ["alpha-only-marker"])
        self.assertEqual(self.get_tool("synthetic-key", "session-b"), ["beta-only-marker"])
        self.assertEqual(self.get_tool("synthetic-key", "session-c"), [])

    def test_missing_session_fails_closed(self):
        with self.assertRaises(ValueError):
            self.get_tool("synthetic-key", None)
        with self.assertRaises(ValueError):
            self.get_tool("synthetic-key", "")

    def test_agent_passes_session_to_retriever(self):
        module = ast.parse(AGENT_SOURCE.read_text())
        calls = [node for node in ast.walk(module) if isinstance(node, ast.Call)]
        retriever_calls = [
            node for node in calls
            if isinstance(node.func, ast.Name) and node.func.id == "get_retriever_tool"
        ]
        self.assertEqual(len(retriever_calls), 1)
        self.assertEqual([arg.id for arg in retriever_calls[0].args], ["api_key", "session_id"])
        agent_calls = [
            node for node in calls
            if isinstance(node.func, ast.Name) and node.func.id == "build_langgraph_agent"
        ]
        self.assertEqual(len(agent_calls), 1)
        self.assertEqual(agent_calls[0].args[-1].id, "session_id")


if __name__ == "__main__":
    unittest.main()
