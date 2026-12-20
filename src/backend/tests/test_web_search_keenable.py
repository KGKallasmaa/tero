from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import SecretStr

from tero.tools.web.tool import WebSearchLangchainTool, parse_result_search
from tero.usage.domain import ToolUsage, UsageType


@pytest.mark.asyncio
async def test_keenable_search_maps_snippets_and_usage():
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = {
        "results": [
            {
                "title": "Keenable Docs",
                "url": "https://docs.keenable.ai",
                "snippet": "Semantic web search for AI agents.",
            }
        ]
    }

    mock_client = AsyncMock()
    mock_client.__aenter__.return_value = mock_client
    mock_client.__aexit__.return_value = False
    mock_client.post = AsyncMock(return_value=mock_response)

    fake_env = SimpleNamespace(
        web_tool_keenable_api_key=SecretStr("kn_test_key"),
        web_tool_keenable_cost_per_1k_searches_usd=4.0,
    )

    tool = WebSearchLangchainTool()
    with patch("tero.tools.web.tool.env", fake_env), patch("tero.tools.web.tool.httpx.AsyncClient", return_value=mock_client):
        results, usage = await tool.keenable_search("agent web search")

    mock_client.post.assert_awaited_once_with(
        "https://api.keenable.ai/v1/search",
        headers={
            "X-API-Key": "kn_test_key",
            "Content-Type": "application/json",
        },
        json={"query": "agent web search", "max_results": 5},
    )
    assert results == {
        "query": "agent web search",
        "results": [
            {
                "title": "Keenable Docs",
                "url": "https://docs.keenable.ai",
                "content": "Semantic web search for AI agents.",
            }
        ],
    }
    assert parse_result_search(str(results)) == [
        {"content": "Semantic web search for AI agents.", "title": "https://docs.keenable.ai"}
    ]
    assert usage.quantity == 1
    assert usage.cost_per_1k_units == 4.0


@pytest.mark.asyncio
async def test_arun_uses_keenable_when_configured_without_tavily():
    fake_env = SimpleNamespace(
        web_tool_tavily_api_key=None,
        web_tool_keenable_api_key=SecretStr("kn_test_key"),
        web_tool_keenable_cost_per_1k_searches_usd=4.0,
    )
    tool = WebSearchLangchainTool()
    with patch("tero.tools.web.tool.env", fake_env), patch.object(
        WebSearchLangchainTool,
        "keenable_search",
        new=AsyncMock(return_value=({"query": "q", "results": []}, ToolUsage(type=UsageType.WEB_SEARCH, quantity=1, cost_per_1k_units=4.0))),
    ) as mock_keenable:
        msg = await tool._arun(query="q", tool_call_id="call_1")

    mock_keenable.assert_awaited_once_with("q")
    assert msg.name == "web_search"
