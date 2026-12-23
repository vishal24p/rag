"""Verify actual console formatting without replacing pytest's log handlers."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

from src import logging_setup


def test_stdout_preserves_tracebacks_but_masks_configured_credentials(tmp_path):
    credentials = dict(
        JEV_API_KEY="synthetic Jev credential",
        DB_PASSWORD="synthetic database credential",
        TEST_TOKEN="synthetic token credential",
        TEST_SECRET="synthetic test secret",
    )
    result = subprocess.run(
        [sys.executable, "-c", """
import logging
import os
from pathlib import Path
import sys
from src import logging_setup
logging_setup.LOG_FILE = Path(sys.argv[1])
logging_setup.setup_logging()
log = logging.getLogger("src.logging_test")
keys = ("JEV_API_KEY", "DB_PASSWORD", "TEST_TOKEN", "TEST_SECRET")
log.error("provider response: %s", " ".join(os.environ[key] for key in keys))
try:
    raise RuntimeError("provider traceback " + " ".join(os.environ[key] for key in keys))
except RuntimeError:
    log.exception("request failed")
""", str(tmp_path / "backend.log")],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, **credentials}, capture_output=True, text=True, check=True,
    )
    assert "provider response:" in result.stdout
    assert "Traceback (most recent call last)" in result.stdout
    assert "RuntimeError: provider traceback" in result.stdout
    for value in credentials.values():
        assert value not in result.stdout
        assert value not in result.stderr


def test_backend_file_captures_raw_and_uvicorn_logs_once_and_appends(tmp_path):
    credentials = dict(
        JEV_API_KEY="synthetic OpenCode credential",
        GETJEVAI_API_KEY="synthetic GetJev credential",
    )
    path = tmp_path / "backend.log"
    command = [sys.executable, "-c", """
import logging
import logging.config
import os
from pathlib import Path
import sys
import warnings
from uvicorn.config import LOGGING_CONFIG
logging.config.dictConfig(LOGGING_CONFIG)
from src import logging_setup
logging_setup.LOG_FILE = Path(sys.argv[1])
logging_setup.setup_logging()
logging_setup.setup_logging()
log = logging.getLogger("src.file_test")
log.info("raw provider response: café status=429 body=quota exhausted key=%s", os.environ["JEV_API_KEY"])
try:
    raise RuntimeError("provider failure " + os.environ["GETJEVAI_API_KEY"])
except RuntimeError:
    log.exception("request failed")
logging.getLogger("uvicorn.error").info("Application startup complete.")
logging.getLogger("uvicorn.access").info('%s - "%s %s HTTP/%s" %d', "127.0.0.1:1234", "POST", "/api/query", "1.1", 503)
warnings.warn("library diagnostic", RuntimeWarning)
""", str(path)]
    for run in (1, 2):
        result = subprocess.run(
            command, cwd=Path(__file__).resolve().parents[1],
            env={**os.environ, **credentials, "PYTHONIOENCODING": "utf-8"},
            capture_output=True, text=True, encoding="utf-8", check=True,
        )
        content = path.read_text(encoding="utf-8")
        assert content.count("raw provider response: café status=429 body=quota exhausted") == run
        assert content.count("Traceback (most recent call last)") == run
        assert content.count("RuntimeError: provider failure") == run
        assert content.count("Application startup complete.") == run
        assert content.count('POST /api/query HTTP/1.1" 503') == run
        assert content.count("RuntimeWarning: library diagnostic") == run
        assert "raw provider response:" in result.stdout
        assert "Application startup complete." in result.stderr
        for value in credentials.values():
            assert value not in content
            assert value not in result.stdout
            assert value not in result.stderr


def test_stdout_only_when_log_to_file_disabled(tmp_path):
    log_path = tmp_path / "backend.log"
    result = subprocess.run(
        [sys.executable, "-c", """
import logging
import os
from pathlib import Path
import sys
from src import logging_setup
logging_setup.LOG_FILE = Path(sys.argv[1])
logging_setup.setup_logging()
logging.getLogger("src.stdout_test").info("container log key=%s", os.environ["JEV_API_KEY"])
""", str(log_path)],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "LOG_TO_FILE": "false", "JEV_API_KEY": "jev-secret-123"},
        capture_output=True, text=True, check=True,
    )
    assert "container log key=[REDACTED]" in result.stdout
    assert "jev-secret-123" not in result.stdout
    assert "jev-secret-123" not in result.stderr
    assert not log_path.exists()


def test_invalid_log_to_file_raises_value_error(monkeypatch):
    monkeypatch.setenv("LOG_TO_FILE", "maybe")
    with pytest.raises(ValueError, match="LOG_TO_FILE must be true or false"):
        logging_setup._file_logging_enabled()


def test_file_logging_oserror_falls_back_to_stdout(tmp_path):
    missing_log = tmp_path / "missing_dir" / "backend.log"
    result = subprocess.run(
        [sys.executable, "-c", """
import logging
from pathlib import Path
import sys
from src import logging_setup
logging_setup.LOG_FILE = Path(sys.argv[1])
logging_setup.setup_logging()
logging.getLogger("src.fallback_test").info("still logging to stdout")
""", str(missing_log)],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "LOG_TO_FILE": "true"},
        capture_output=True, text=True, check=True,
    )
    assert "file logging disabled; could not open" in result.stdout
    assert "still logging to stdout" in result.stdout
    assert not missing_log.exists()
