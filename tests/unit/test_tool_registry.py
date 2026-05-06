"""Unit tests for utils/tool_registry.py — resolve_tools error handling (Requirement 4.3)."""
import pytest

from utils.tool_registry import ToolSpec, resolve_tools


class TestResolveTools:
    """Tests for resolve_tools()."""

    def test_known_tool_returns_correct_spec(self):
        result = resolve_tools(["wikipedia_search"])
        assert "wikipedia_search" in result
        assert isinstance(result["wikipedia_search"], ToolSpec)
        assert result["wikipedia_search"].name == "wikipedia_search"

    def test_multiple_known_tools_returned(self):
        result = resolve_tools(["wikipedia_search", "python_calculator"])
        assert set(result.keys()) == {"wikipedia_search", "python_calculator"}

    def test_all_four_known_tools_returned(self):
        names = ["wikipedia_search", "wikipedia_lookup", "python_calculator", "python_executor"]
        result = resolve_tools(names)
        assert set(result.keys()) == set(names)

    def test_unknown_tool_raises_value_error(self):
        with pytest.raises(ValueError, match="nonexistent_tool"):
            resolve_tools(["nonexistent_tool"])

    def test_unknown_tool_error_lists_available_tools(self):
        with pytest.raises(ValueError, match="wikipedia_search"):
            resolve_tools(["nonexistent_tool"])

    def test_mixed_known_and_unknown_raises_value_error(self):
        with pytest.raises(ValueError, match="bad_tool"):
            resolve_tools(["wikipedia_search", "bad_tool"])

    def test_empty_list_returns_empty_dict(self):
        result = resolve_tools([])
        assert result == {}

    def test_error_is_value_error_not_key_error(self):
        with pytest.raises(ValueError):
            resolve_tools(["nonexistent_tool"])
