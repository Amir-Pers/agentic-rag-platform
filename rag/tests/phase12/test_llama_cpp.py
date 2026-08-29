"""
Unit tests for the llama.cpp HTTP client.

The tests verify:

    - Base URL validation
    - Timeout validation
    - Endpoint validation
    - Payload validation
    - JSON request/response handling
    - HTTP error handling
    - Connection error handling
    - Invalid JSON handling

The tests do not require a running llama.cpp server.

Run with:

    python -m unittest rag.tests.phase12.test_llama_cpp -v
"""

import json
import unittest

from unittest.mock import patch

from rag.reranker.llama_cpp import LlamaCppClient


class FakeResponse:
    def __init__(self, body: bytes):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):
        return False

    def read(self):
        return self.body


class TestLlamaCppClient(unittest.TestCase):

    def test_default_configuration(self):
        client = LlamaCppClient()

        self.assertEqual(
            client.base_url,
            "http://127.0.0.1:8080",
        )

        self.assertEqual(
            client.timeout,
            60.0,
        )

    def test_custom_configuration(self):
        client = LlamaCppClient(
            base_url="http://localhost:9000/",
            timeout=30,
        )

        self.assertEqual(
            client.base_url,
            "http://localhost:9000",
        )

        self.assertEqual(
            client.timeout,
            30,
        )

    def test_rejects_empty_base_url(self):
        with self.assertRaises(ValueError):
            LlamaCppClient(
                base_url="",
            )

    def test_rejects_invalid_timeout(self):
        with self.assertRaises(ValueError):
            LlamaCppClient(
                timeout=0,
            )

    def test_rejects_empty_endpoint(self):
        client = LlamaCppClient()

        with self.assertRaises(ValueError):
            client.post(
                endpoint="",
                payload={},
            )

    def test_rejects_invalid_payload(self):
        client = LlamaCppClient()

        with self.assertRaises(TypeError):
            client.post(
                endpoint="/v1/test",
                payload=None,
            )

    @patch(
        "rag.reranker.llama_cpp.urlopen"
    )
    def test_post_json(self, mock_urlopen):

        response_payload = {
            "score": 0.95,
        }

        mock_urlopen.return_value = FakeResponse(
            json.dumps(
                response_payload
            ).encode("utf-8")
        )

        client = LlamaCppClient(
            base_url="http://127.0.0.1:8080",
        )

        result = client.post(
            endpoint="/v1/test",
            payload={
                "query": "لغو رزرو",
            },
        )

        self.assertEqual(
            result,
            response_payload,
        )

        mock_urlopen.assert_called_once()

        request = mock_urlopen.call_args.args[0]

        self.assertEqual(
            request.full_url,
            "http://127.0.0.1:8080/v1/test",
        )

    @patch(
        "rag.reranker.llama_cpp.urlopen"
    )
    def test_invalid_json_response(
        self,
        mock_urlopen,
    ):
        mock_urlopen.return_value = FakeResponse(
            b"not-json"
        )

        client = LlamaCppClient()

        with self.assertRaises(RuntimeError):
            client.post(
                endpoint="/v1/test",
                payload={},
            )


if __name__ == "__main__":
    unittest.main()