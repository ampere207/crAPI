"""Integration check for session filtering with a real, in-memory Chroma collection."""

import ast
import unittest
from pathlib import Path
from uuid import uuid4


SOURCE = Path(__file__).resolve().parents[1] / "src/chatbot/retrieverutils.py"


def load_function(namespace):
    module = ast.parse(SOURCE.read_text())
    function = next(
        node for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == "get_retriever_tool"
    )
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace["get_retriever_tool"]


class SyntheticEmbeddings:
    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        return [float(len(text) % 7 + 1), 1.0, 0.5]


class ChromaSessionIsolationTest(unittest.TestCase):
    def test_real_chroma_returns_only_current_session(self):
        try:
            import chromadb
            from langchain_chroma import Chroma
            from langchain_core.documents import Document
        except ImportError as error:
            self.skipTest(f"Chatbot dependencies unavailable: {error}")

        client = chromadb.EphemeralClient()
        vectorstore = Chroma(
            client=client,
            collection_name=f"secureloop-{uuid4().hex}",
            embedding_function=SyntheticEmbeddings(),
        )
        vectorstore.add_documents([
            Document(page_content="shared topic alpha marker", metadata={"session_id": "session-a"}),
            Document(page_content="shared topic beta marker", metadata={"session_id": "session-b"}),
        ])
        get_tool = load_function({
            "get_chroma_vectorstore": lambda api_key: vectorstore,
            "create_retriever_tool": lambda retriever, **kwargs: retriever,
        })

        alpha = get_tool("synthetic-key", "session-a").invoke("shared topic")
        beta = get_tool("synthetic-key", "session-b").invoke("shared topic")
        unknown = get_tool("synthetic-key", "session-c").invoke("shared topic")

        self.assertEqual([doc.page_content for doc in alpha], ["shared topic alpha marker"])
        self.assertEqual([doc.page_content for doc in beta], ["shared topic beta marker"])
        self.assertEqual(unknown, [])


if __name__ == "__main__":
    unittest.main()
