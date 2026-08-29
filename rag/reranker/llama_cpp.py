import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class LlamaCppClient:
    """
    HTTP client for communicating with a llama.cpp server.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        timeout: float = 60.0,
    ):
        if not base_url or not base_url.strip():
            raise ValueError("base_url cannot be empty")

        if timeout <= 0:
            raise ValueError(
                "timeout must be greater than 0"
            )

        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def post(
        self,
        endpoint: str,
        payload: dict,
    ) -> dict:
        """
        Send a JSON POST request to the llama.cpp server.
        """

        if not endpoint or not endpoint.strip():
            raise ValueError(
                "endpoint cannot be empty"
            )

        if not isinstance(payload, dict):
            raise TypeError(
                "payload must be a dict"
            )

        url = (
            f"{self.base_url}/"
            f"{endpoint.lstrip('/')}"
        )

        data = json.dumps(
            payload,
            ensure_ascii=False,
        ).encode("utf-8")

        request = Request(
            url=url,
            data=data,
            headers={
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urlopen(
                request,
                timeout=self.timeout,
            ) as response:
                response_body = response.read()

        except HTTPError as exc:
            raise RuntimeError(
                "llama.cpp server returned HTTP "
                f"{exc.code}"
            ) from exc

        except URLError as exc:
            raise RuntimeError(
                "Could not connect to llama.cpp server"
            ) from exc

        try:
            return json.loads(
                response_body.decode("utf-8")
            )
        except (
            UnicodeDecodeError,
            json.JSONDecodeError,
        ) as exc:
            raise RuntimeError(
                "Invalid JSON response from llama.cpp server"
            ) from exc

    def rerank(
        self,
        query: str,
        documents: list[str],
        model: str,
    ) -> list[dict]:
        """
        Rerank documents using llama.cpp's reranking API.

        Returns:
            A list containing document indexes and
            their relevance scores.
        """

        if not query or not query.strip():
            raise ValueError(
                "Query cannot be empty"
            )

        if not isinstance(documents, list):
            raise TypeError(
                "documents must be a list"
            )

        if not documents:
            return []

        if any(
            not isinstance(document, str)
            for document in documents
        ):
            raise TypeError(
                "All documents must be strings"
            )

        if not model or not model.strip():
            raise ValueError(
                "model cannot be empty"
            )

        response = self.post(
            endpoint="/v1/rerank",
            payload={
                "model": model,
                "query": query,
                "documents": documents,
            },
        )

        results = response.get("results")

        if not isinstance(results, list):
            raise RuntimeError(
                "Invalid reranking response: "
                "'results' is missing or invalid"
            )

        return results