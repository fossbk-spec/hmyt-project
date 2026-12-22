"""Unit tests cho OllamaClient sử dụng mock HTTP (100% offline)."""

import unittest
from unittest.mock import MagicMock, patch

import httpx

from llm.config import LLMConfig
from llm.ollama_client import OllamaClient


class TestOllamaClient(unittest.TestCase):
    def setUp(self) -> None:
        self.config = LLMConfig(ollama_base_url="http://localhost:11434", model_name="qwen2.5:3b")
        self.client = OllamaClient(self.config)

    @patch("httpx.Client.get")
    def test_is_available_true(self, mock_get: MagicMock) -> None:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_get.return_value = mock_resp

        self.assertTrue(self.client.is_available())

    @patch("httpx.Client.get")
    def test_is_available_false_on_connect_error(self, mock_get: MagicMock) -> None:
        mock_get.side_effect = httpx.ConnectError("Connection refused")
        self.assertFalse(self.client.is_available())

    @patch("httpx.Client.get")
    def test_list_models_and_has_model(self, mock_get: MagicMock) -> None:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "models": [{"name": "qwen2.5:3b"}, {"name": "llama3.2:1b"}]
        }
        mock_get.return_value = mock_resp

        models = self.client.list_models()
        self.assertEqual(models, ["qwen2.5:3b", "llama3.2:1b"])
        self.assertTrue(self.client.has_model("qwen2.5:3b"))
        self.assertFalse(self.client.has_model("mistral:7b"))

    @patch("httpx.Client.post")
    def test_generate_chat_success(self, mock_post: MagicMock) -> None:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "message": {"content": "Phân tích lâm sàng: Bệnh nhân suy giáp nguyên phát."}
        }
        mock_post.return_value = mock_resp

        reply = self.client.generate_chat("System prompt", "User prompt")
        self.assertIn("suy giáp nguyên phát", reply)

    @patch("httpx.Client.post")
    def test_generate_chat_timeout(self, mock_post: MagicMock) -> None:
        mock_post.side_effect = httpx.TimeoutException("Read timed out")
        with self.assertRaises(TimeoutError):
            self.client.generate_chat("System", "User")


if __name__ == "__main__":
    unittest.main()
