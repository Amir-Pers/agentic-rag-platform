"""
Run with:
    python -m unittest agent.tests.phase18.test_agent_integration -v
"""

from __future__ import annotations

import unittest

from agent.agent import create_hotel_agent


class AgentIntegrationTests(unittest.TestCase):

    def test_real_agent_with_ollama(self):
        agent = create_hotel_agent()

        result = agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "سلام. خودت را در یک جمله معرفی کن.",
                    }
                ]
            }
        )

        self.assertIsInstance(result, dict)
        self.assertIn("messages", result)

        messages = result["messages"]

        self.assertGreater(len(messages), 0)

        last_message = messages[-1]

        self.assertTrue(
            hasattr(last_message, "content")
        )

        self.assertTrue(
            str(last_message.content).strip()
        )


if __name__ == "__main__":
    unittest.main()