import json
from hashlib import sha256
from typing import Any

from redis import Redis
from redis.exceptions import RedisError
from tavily import TavilyClient

from supportflow.config import Settings
from supportflow.tools.schemas import SearchProductUpdatesInput


class TavilySearchTool:
    name = "search_product_updates"
    requires_approval = False

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.local_cache: dict[str, dict[str, Any]] = {}
        self.redis: Redis | None = None
        if settings.redis_url:
            try:
                client = Redis.from_url(settings.redis_url, decode_responses=True)
                client.ping()
                self.redis = client
            except RedisError:
                pass

    def search(self, arguments: dict[str, Any]) -> dict[str, Any]:
        request = SearchProductUpdatesInput.model_validate(arguments)
        allowed = {
            domain.strip().casefold()
            for domain in self.settings.tavily_allowed_domains.split(",")
            if domain.strip()
        }
        requested = set(request.include_domains)
        if allowed and requested - allowed:
            raise ValueError(
                f"Search domains are not allowlisted: {sorted(requested - allowed)}"
            )
        domains = sorted(requested or allowed)
        normalized = request.model_copy(update={"include_domains": domains})
        cache_key = sha256(normalized.model_dump_json().encode()).hexdigest()
        if cached := self._cache_get(cache_key):
            return {**cached, "cached": True}

        result = self._mock_search(normalized) if self.settings.tavily_mock_mode else self._real_search(normalized)
        self._cache_set(cache_key, result)
        return {**result, "cached": False}

    def _real_search(self, request: SearchProductUpdatesInput) -> dict[str, Any]:
        if not self.settings.tavily_api_key:
            raise ValueError("TAVILY_API_KEY is required when mock mode is disabled")
        client = TavilyClient(api_key=self.settings.tavily_api_key)
        response = client.search(
            query=request.query,
            max_results=request.max_results,
            topic=request.topic,
            search_depth="basic",
            include_domains=request.include_domains or None,
            include_answer=False,
            include_raw_content=False,
        )
        return {
            "query": request.query,
            "results": [self._sanitize(item) for item in response.get("results", [])],
        }

    @staticmethod
    def _mock_search(request: SearchProductUpdatesInput) -> dict[str, Any]:
        domain = request.include_domains[0] if request.include_domains else "example.com"
        return {
            "query": request.query,
            "results": [{
                "title": "Mock product update",
                "url": f"https://{domain}/product-updates",
                "content": "A mock product update used for safe local testing.",
                "published_date": None,
                "score": 1.0,
            }],
        }

    @staticmethod
    def _sanitize(item: dict[str, Any]) -> dict[str, Any]:
        return {
            "title": str(item.get("title", ""))[:300],
            "url": str(item.get("url", ""))[:2_000],
            "content": str(item.get("content", ""))[:1_500],
            "published_date": item.get("published_date"),
            "score": item.get("score"),
        }

    def _cache_get(self, key: str) -> dict[str, Any] | None:
        if self.redis:
            try:
                value = self.redis.get(f"supportflow:web-search:{key}")
                return json.loads(value) if value else None
            except RedisError:
                pass
        return self.local_cache.get(key)

    def _cache_set(self, key: str, value: dict[str, Any]) -> None:
        self.local_cache[key] = value
        if self.redis:
            try:
                self.redis.setex(
                    f"supportflow:web-search:{key}",
                    self.settings.tavily_cache_ttl_seconds,
                    json.dumps(value),
                )
            except RedisError:
                pass
