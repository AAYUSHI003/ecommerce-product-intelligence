"""
Tests for src/rag/rag_pipeline.py

Uses unittest.mock to patch Chroma and Groq — no vector DB, no API key needed.
"""
import sys
import os
import pytest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ---------------------------------------------------------------------------
# Tests for ask_question
# ---------------------------------------------------------------------------

class TestAskQuestion:

    def _make_mock_collection(self, docs):
        """Returns a mock ChromaDB collection whose .query() returns docs."""
        mock_collection = MagicMock()
        mock_collection.query.return_value = {"documents": [docs]}
        return mock_collection

    def _make_mock_groq_response(self, answer_text):
        """Returns a mock Groq client whose chat.completions.create returns answer_text."""
        mock_response = MagicMock()
        mock_response.choices[0].message.content = answer_text
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        return mock_client

    def test_returns_answer_when_docs_found(self):
        """When ChromaDB returns documents, Groq answer should be returned."""
        from src.rag import rag_pipeline

        mock_collection = self._make_mock_collection(
            ["Product: X\nRating: 5\nReview: Great moisturizer!"]
        )
        mock_client = self._make_mock_groq_response("This product moisturizes well.")

        with patch.object(rag_pipeline, "get_collection", return_value=mock_collection):
            with patch.object(rag_pipeline, "client", mock_client):
                answer = rag_pipeline.ask_question("Does it moisturize?", parent_asin="B001")

        assert answer == "This product moisturizes well."

    def test_returns_fallback_when_no_docs(self):
        """When ChromaDB returns no documents, fallback message is returned."""
        from src.rag import rag_pipeline

        mock_collection = self._make_mock_collection([])  # empty results

        with patch.object(rag_pipeline, "get_collection", return_value=mock_collection):
            answer = rag_pipeline.ask_question("Any questions?", parent_asin="B001")

        assert "enough review data" in answer.lower() or "isn't" in answer.lower()

    def test_parent_asin_filter_passed_to_query(self):
        """When parent_asin is provided, the 'where' filter must be sent to Chroma."""
        from src.rag import rag_pipeline

        mock_collection = self._make_mock_collection(["Some review text"])
        mock_client = self._make_mock_groq_response("Grounded answer.")

        with patch.object(rag_pipeline, "get_collection", return_value=mock_collection):
            with patch.object(rag_pipeline, "client", mock_client):
                rag_pipeline.ask_question("Is it fragrance-free?", parent_asin="B999")

        call_kwargs = mock_collection.query.call_args[1]
        assert "where" in call_kwargs
        assert call_kwargs["where"] == {"parent_asin": "B999"}

    def test_no_parent_asin_sends_no_where_filter(self):
        """When parent_asin is None, no 'where' filter should be sent to Chroma."""
        from src.rag import rag_pipeline

        mock_collection = self._make_mock_collection(["Some review"])
        mock_client = self._make_mock_groq_response("Answer without filter.")

        with patch.object(rag_pipeline, "get_collection", return_value=mock_collection):
            with patch.object(rag_pipeline, "client", mock_client):
                rag_pipeline.ask_question("General question?")

        call_kwargs = mock_collection.query.call_args[1]
        assert "where" not in call_kwargs

    def test_groq_called_with_question_in_prompt(self):
        """The user's question must appear in the prompt sent to Groq."""
        from src.rag import rag_pipeline

        mock_collection = self._make_mock_collection(["A helpful review"])
        mock_client = self._make_mock_groq_response("Good answer.")

        with patch.object(rag_pipeline, "get_collection", return_value=mock_collection):
            with patch.object(rag_pipeline, "client", mock_client):
                rag_pipeline.ask_question("Does this smell good?", parent_asin="B001")

        create_call = mock_client.chat.completions.create.call_args
        messages = create_call[1]["messages"]
        user_content = messages[0]["content"]
        assert "Does this smell good?" in user_content
