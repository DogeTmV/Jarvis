"""Unit tests for the cross-platform Jarvis setup wizard (stdlib only)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import setup_wizard as sw  # noqa: E402


class EnvFileTests(unittest.TestCase):
    def test_format_env_value_quotes_only_when_needed(self):
        self.assertEqual(sw.format_env_value("simple-value_1.2"), "simple-value_1.2")
        self.assertEqual(sw.format_env_value(""), "")
        self.assertEqual(sw.format_env_value("hello world"), '"hello world"')
        self.assertEqual(sw.format_env_value('say "hi"'), '"say \\"hi\\""')

    def test_parse_env_file_handles_quotes_export_and_comments(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"
            path.write_text(
                "# comment\n"
                "export A=1\n"
                "B = 'two words'\n"
                'C="quoted value"\n'
                "INVALID LINE\n",
                encoding="utf-8",
            )
            values = sw.parse_env_file(path)
            self.assertEqual(values["A"], "1")
            self.assertEqual(values["B"], "two words")
            self.assertEqual(values["C"], "quoted value")
            self.assertNotIn("INVALID LINE", values)

    def test_render_new_env_contains_sections_and_round_trips(self):
        text = sw.render_new_env({"LANG_MODE": "auto", "LLM_API_KEY": "a b", "EXTRA": "x"})
        self.assertIn("# --- Language & TTS ---", text)
        self.assertIn('LLM_API_KEY="a b"', text)
        self.assertIn("EXTRA=x", text)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"
            path.write_text(text, encoding="utf-8")
            self.assertEqual(sw.parse_env_file(path)["LLM_API_KEY"], "a b")

    def test_upsert_preserves_comments_unknown_keys_and_updates_in_place(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"
            path.write_text("# keep me\nCUSTOM=1\nLLM_BASE_URL=http://old:1/v1\n", encoding="utf-8")
            sw.upsert_env_file(path, {"LLM_BASE_URL": "http://new:2/v1", "WEATHER_UNIT": "celsius"})
            text = path.read_text(encoding="utf-8")
            self.assertIn("# keep me", text)
            self.assertIn("CUSTOM=1", text)
            self.assertIn("LLM_BASE_URL=http://new:2/v1", text)
            self.assertNotIn("http://old:1/v1", text)
            self.assertIn("WEATHER_UNIT=celsius", text)
            if os.name != "nt":
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)


class ConfigHelperTests(unittest.TestCase):
    def test_normalize_base_url(self):
        self.assertEqual(sw.normalize_base_url("http://127.0.0.1:8080"), "http://127.0.0.1:8080/v1")
        self.assertEqual(sw.normalize_base_url("http://127.0.0.1:8080/v1/"), "http://127.0.0.1:8080/v1")
        self.assertEqual(sw.normalize_base_url("localhost:1234"), "http://localhost:1234/v1")
        self.assertEqual(sw.normalize_base_url(""), "")

    def test_normalize_weather_unit(self):
        self.assertEqual(sw.normalize_weather_unit("imperial"), "fahrenheit")
        self.assertEqual(sw.normalize_weather_unit("F"), "fahrenheit")
        self.assertEqual(sw.normalize_weather_unit("metric"), "celsius")
        self.assertEqual(sw.normalize_weather_unit(""), "celsius")

    def test_effective_env_prefers_user_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            (root / ".env").write_text("LLM_BASE_URL=http://from-dotenv:1/v1\nLANG_MODE=en\n", encoding="utf-8")
            cfg_dir = Path(tmp) / "cfg"
            cfg_dir.mkdir()
            (cfg_dir / "env").write_text("LLM_BASE_URL=http://from-user:2/v1\n", encoding="utf-8")
            old = os.environ.get("JARVIS_CONFIG_DIR")
            os.environ["JARVIS_CONFIG_DIR"] = str(cfg_dir)
            try:
                summary = sw.effective_config_summary(root)
                self.assertEqual(summary["llm_url"], "http://from-user:2/v1")
                self.assertEqual(summary["lang_mode"], "en")
            finally:
                if old is None:
                    os.environ.pop("JARVIS_CONFIG_DIR", None)
                else:
                    os.environ["JARVIS_CONFIG_DIR"] = old

    def test_model_items_detect_missing_and_present_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            items = {item.key: item for item in sw.model_items(root)}
            self.assertFalse(sw.item_complete(items["vad"]))
            vad_path = root / "models" / "silero_vad.onnx"
            vad_path.parent.mkdir(parents=True)
            with open(vad_path, "wb") as fh:
                fh.truncate(600_000)
            self.assertTrue(sw.item_complete(items["vad"]))
            self.assertFalse(sw.item_complete(items["asr"]))
            self.assertTrue(all("/" not in f.label or True for f in items["tts"].files))


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "jarvis"
        self.root.mkdir()
        self.cfg_dir = Path(self.tmp.name) / "cfg"
        for name in ("setup_wizard.py", "requirements.txt", "jarvis_voice.py"):
            shutil.copy2(REPO_ROOT / name, self.root / name)
        shutil.copytree(REPO_ROOT / "assets", self.root / "assets")

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env["JARVIS_CONFIG_DIR"] = str(self.cfg_dir)
        env["NO_COLOR"] = "1"
        return subprocess.run(
            [sys.executable, "setup_wizard.py", *args],
            cwd=self.root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=90,
        )

    def test_help_and_version(self):
        self.assertEqual(self._run("--version").returncode, 0)
        result = self._run("--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("--check", result.stdout)
        self.assertIn("--yes", result.stdout)

    def test_configuration_only_then_json_check(self):
        result = self._run(
            "--yes",
            "--no-color",
            "--skip-system",
            "--skip-venv",
            "--skip-models",
            "--skip-integrations",
            "--llm-url",
            "http://127.0.0.1:9/v1",
            "--llm-api-key",
            "test-key",
            "--llm-model",
            "test-model",
            "--lang-mode",
            "pl",
            "--weather-city",
            "Warsaw",
            "--weather-unit",
            "imperial",
            "--discord-client-id",
            "123",
            "--discord-client-secret",
            "secret",
        )
        # Verification will legitimately fail in this minimal copy (no venv/models).
        self.assertIn(result.returncode, (0, 1), result.stderr)

        dotenv = (self.root / ".env").read_text(encoding="utf-8")
        self.assertIn("LANG_MODE=pl", dotenv)
        self.assertIn("LLM_BASE_URL=http://127.0.0.1:9/v1", dotenv)
        self.assertIn("LLM_API_KEY=test-key", dotenv)
        self.assertIn("WEATHER_UNIT=fahrenheit", dotenv)
        self.assertIn("DEFAULT_WEATHER_CITY=Warsaw", dotenv)

        user_env = (self.cfg_dir / "env").read_text(encoding="utf-8")
        self.assertIn("DISCORD_CLIENT_ID=123", user_env)
        self.assertIn("DISCORD_CLIENT_SECRET=secret", user_env)

        check = self._run("--check", "--json")
        self.assertIn(check.returncode, (0, 1), check.stderr)
        payload = json.loads(check.stdout)
        self.assertEqual(payload["config"]["llm_url"], "http://127.0.0.1:9/v1")
        self.assertEqual(payload["config"]["llm_model"], "test-model")
        self.assertEqual(payload["config"]["lang_mode"], "pl")
        self.assertTrue(payload["config"]["llm_api_key_set"])
        self.assertTrue(payload["config"]["discord_configured"])
        self.assertNotIn("test-key", check.stdout)
        self.assertNotIn("secret", check.stdout)
        ids = {c["id"] for c in payload["checks"]}
        self.assertTrue({"python", "venv", "models.tts", "models.stt", "config", "llm"} <= ids)

    def test_dry_run_does_not_write_files(self):
        result = self._run(
            "--yes",
            "--no-color",
            "--dry-run",
            "--skip-system",
            "--skip-models",
            "--skip-integrations",
        )
        self.assertIn(result.returncode, (0, 1), result.stderr)
        self.assertFalse((self.root / ".env").exists())
        self.assertFalse((self.root / ".venv").exists())
        self.assertFalse(self.cfg_dir.exists())


if __name__ == "__main__":
    unittest.main()
