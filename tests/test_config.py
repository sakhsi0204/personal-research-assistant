import pytest

from app import config


def test_paths_are_inside_project_data_folder():
    assert config.DATA_DIR == config.PROJECT_ROOT / "data"
    for path in (config.PDF_DIR, config.TEXT_DIR, config.INDEX_DIR, config.DB_PATH):
        assert config.DATA_DIR in path.parents


def test_numeric_settings_have_sensible_values():
    assert config.CHUNK_SIZE is None or config.CHUNK_SIZE > 0
    assert config.CHUNK_OVERLAP is None or config.CHUNK_OVERLAP >= 0
    assert config.TOP_K >= 1
    assert config.AUTO_CHUNK_CEILING > 0
    assert 0 <= config.AUTO_OVERLAP_RATIO < 1


def test_ensure_dirs_creates_folders(tmp_data_dir):
    config.ensure_dirs()
    for folder in (config.DATA_DIR, config.PDF_DIR, config.TEXT_DIR, config.INDEX_DIR):
        assert folder.is_dir()


def test_ensure_dirs_can_run_twice(tmp_data_dir):
    config.ensure_dirs()
    config.ensure_dirs()
    assert config.PDF_DIR.is_dir()


def test_env_example_parses_to_valid_settings():
    from dotenv import dotenv_values
    values = dotenv_values(config.PROJECT_ROOT / ".env.example")
    assert values["GEMINI_MODEL"] == "gemini-3.5-flash-lite"   # inline comment not included
    assert values["GEMINI_THINKING_LEVEL"] == ""
    assert values["CHUNK_SIZE"] == "auto"
    assert values["CHUNK_OVERLAP"] == "auto"
    assert int(values["TOP_K"]) >= 1


def test_chunk_settings_default_to_auto():
    # Sized from the embedding model at run time (see library.chunk_settings)
    assert config.CHUNK_SIZE is None
    assert config.CHUNK_OVERLAP is None


@pytest.mark.parametrize("raw, expected", [("auto", None), ("AUTO", None), ("", None),
                                           (" 300 ", 300), ("0", 0)])
def test_int_or_auto(monkeypatch, raw, expected):
    monkeypatch.setenv("SOME_SETTING", raw)
    assert config._int_or_auto("SOME_SETTING") == expected


def test_int_or_auto_rejects_junk(monkeypatch):
    monkeypatch.setenv("SOME_SETTING", "big")
    with pytest.raises(ValueError, match="SOME_SETTING"):
        config._int_or_auto("SOME_SETTING")
