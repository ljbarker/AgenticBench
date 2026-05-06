"""Unit tests for utils/config.py — required field validation (Requirement 1.5)."""
import pytest

from utils.config import _validate_required_fields


class TestValidateRequiredFields:
    """Tests for _validate_required_fields helper."""

    # --- happy path ---

    def test_valid_config_passes(self):
        _validate_required_fields({"framework": "autogen", "model": "gpt-4o-mini"})

    # --- framework field ---

    def test_missing_framework_raises_value_error(self):
        with pytest.raises(ValueError, match="framework"):
            _validate_required_fields({"model": "gpt-4o-mini"})

    def test_empty_framework_raises_value_error(self):
        with pytest.raises(ValueError, match="framework"):
            _validate_required_fields({"framework": "", "model": "gpt-4o-mini"})

    def test_whitespace_only_framework_raises_value_error(self):
        with pytest.raises(ValueError, match="framework"):
            _validate_required_fields({"framework": "   ", "model": "gpt-4o-mini"})

    def test_none_framework_raises_value_error(self):
        with pytest.raises(ValueError, match="framework"):
            _validate_required_fields({"framework": None, "model": "gpt-4o-mini"})

    def test_non_string_framework_raises_value_error(self):
        with pytest.raises(ValueError, match="framework"):
            _validate_required_fields({"framework": 123, "model": "gpt-4o-mini"})

    # --- model field ---

    def test_missing_model_raises_value_error(self):
        with pytest.raises(ValueError, match="model"):
            _validate_required_fields({"framework": "autogen"})

    def test_empty_model_raises_value_error(self):
        with pytest.raises(ValueError, match="model"):
            _validate_required_fields({"framework": "autogen", "model": ""})

    def test_whitespace_only_model_raises_value_error(self):
        with pytest.raises(ValueError, match="model"):
            _validate_required_fields({"framework": "autogen", "model": "  "})

    def test_none_model_raises_value_error(self):
        with pytest.raises(ValueError, match="model"):
            _validate_required_fields({"framework": "autogen", "model": None})

    def test_non_string_model_raises_value_error(self):
        with pytest.raises(ValueError, match="model"):
            _validate_required_fields({"framework": "autogen", "model": 42})

    # --- error type is ValueError, not TypeError ---

    def test_raises_value_error_not_type_error_for_missing_framework(self):
        with pytest.raises(ValueError):
            _validate_required_fields({"model": "gpt-4o-mini"})

    def test_raises_value_error_not_type_error_for_missing_model(self):
        with pytest.raises(ValueError):
            _validate_required_fields({"framework": "autogen"})

    # --- error message content ---

    def test_error_message_names_framework_field(self):
        with pytest.raises(ValueError, match="'framework'"):
            _validate_required_fields({"model": "gpt-4o-mini"})

    def test_error_message_names_model_field(self):
        with pytest.raises(ValueError, match="'model'"):
            _validate_required_fields({"framework": "autogen"})


class TestLoadConfigApiKeySubstitution:
    """Regression tests for API key placeholder substitution (Requirements 1.2, 1.5)."""

    def _write_yaml(self, tmp_path, content: str) -> str:
        p = tmp_path / "config.yaml"
        p.write_text(content)
        return str(p)

    def test_placeholder_api_key_replaced_with_env_var(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
        path = self._write_yaml(
            tmp_path,
            "framework: autogen\nmodel: gpt-4o-mini\napi_key: YOUR_API_KEY_HERE\n",
        )
        from utils.config import load_config
        cfg = load_config(path)
        assert cfg.api_key == "sk-test-key"

    def test_empty_api_key_replaced_with_env_var(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-env-key")
        path = self._write_yaml(
            tmp_path,
            "framework: autogen\nmodel: gpt-4o-mini\napi_key: ''\n",
        )
        from utils.config import load_config
        cfg = load_config(path)
        assert cfg.api_key == "sk-env-key"

    def test_missing_framework_raises_before_execution(self, tmp_path):
        path = self._write_yaml(tmp_path, "model: gpt-4o-mini\n")
        from utils.config import load_config
        with pytest.raises(ValueError, match="framework"):
            load_config(path)

    def test_missing_model_raises_before_execution(self, tmp_path):
        path = self._write_yaml(tmp_path, "framework: autogen\n")
        from utils.config import load_config
        with pytest.raises(ValueError, match="model"):
            load_config(path)
