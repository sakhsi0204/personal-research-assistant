from app import config


def test_paths_are_inside_project_data_folder():
    assert config.DATA_DIR == config.PROJECT_ROOT / "data"
    for path in (config.PDF_DIR, config.TEXT_DIR, config.INDEX_DIR, config.DB_PATH):
        assert config.DATA_DIR in path.parents


def test_numeric_settings_have_sensible_values():
    assert config.CHUNK_SIZE > 0
    assert 0 <= config.CHUNK_OVERLAP < config.CHUNK_SIZE
    assert config.TOP_K >= 1


def test_ensure_dirs_creates_folders(tmp_data_dir):
    config.ensure_dirs()
    for folder in (config.DATA_DIR, config.PDF_DIR, config.TEXT_DIR, config.INDEX_DIR):
        assert folder.is_dir()


def test_ensure_dirs_can_run_twice(tmp_data_dir):
    config.ensure_dirs()
    config.ensure_dirs()
    assert config.PDF_DIR.is_dir()
