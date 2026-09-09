"""
Run with:
    python -m unittest agent.tests.phase18.test_agent -v
"""

from __future__ import annotations

import unittest
from unittest.mock import patch
from agent.tools.sql_tools import SQL_TOOLS


class AgentCoreTests(unittest.TestCase):

    @patch("agent.agent.ChatOllama")
    @patch("agent.agent.create_agent")
    def test_create_hotel_agent(
        self,
        mock_create_agent,
        mock_chat_ollama,
    ):
        from agent.agent import create_hotel_agent

        mock_llm = mock_chat_ollama.return_value
        mock_agent = mock_create_agent.return_value

        result = create_hotel_agent()

        self.assertIs(result, mock_agent)

        mock_chat_ollama.assert_called_once_with(
            model="qwen3:8b",
        )

        mock_create_agent.assert_called_once()

        kwargs = mock_create_agent.call_args.kwargs

        self.assertIs(kwargs["model"], mock_llm)
        self.assertEqual(kwargs["tools"], SQL_TOOLS)
        self.assertIn(
            "hotel assistant",
            kwargs["system_prompt"],
        )

    @patch("agent.agent.ChatOllama")
    def test_unsupported_provider_is_rejected(
        self,
        mock_chat_ollama,
    ):
        import agent.agent as agent_module

        original_provider = agent_module.AGENT_LLM_PROVIDER

        try:
            agent_module.AGENT_LLM_PROVIDER = "unsupported"

            from agent.agent import create_hotel_agent

            with self.assertRaises(ValueError):
                create_hotel_agent()

            mock_chat_ollama.assert_not_called()

        finally:
            agent_module.AGENT_LLM_PROVIDER = original_provider


if __name__ == "__main__":
    unittest.main()