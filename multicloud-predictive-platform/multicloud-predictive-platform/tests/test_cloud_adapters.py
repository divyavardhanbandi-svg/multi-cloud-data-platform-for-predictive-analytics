from src.cloud.local_adapter import LocalStorageAdapter


def test_local_upload_download_bytes(tmp_path):
    adapter = LocalStorageAdapter(root_dir=tmp_path / "lake")
    adapter.upload_bytes(b"hello world", "folder/file.txt")

    assert adapter.exists("folder/file.txt")
    assert adapter.download_bytes("folder/file.txt") == b"hello world"


def test_local_upload_download_file(tmp_path):
    adapter = LocalStorageAdapter(root_dir=tmp_path / "lake")
    src = tmp_path / "source.txt"
    src.write_text("payload")

    uri = adapter.upload_file(src, "data/source.txt")
    assert "source.txt" in uri

    dest = tmp_path / "downloaded.txt"
    adapter.download_file("data/source.txt", dest)
    assert dest.read_text() == "payload"


def test_list_objects(tmp_path):
    adapter = LocalStorageAdapter(root_dir=tmp_path / "lake")
    adapter.upload_bytes(b"a", "raw/a.csv")
    adapter.upload_bytes(b"b", "raw/b.csv")
    adapter.upload_bytes(b"c", "processed/c.parquet")

    raw_objects = adapter.list_objects("raw")
    assert len(raw_objects) == 2


def test_delete_object(tmp_path):
    adapter = LocalStorageAdapter(root_dir=tmp_path / "lake")
    adapter.upload_bytes(b"data", "key.txt")
    assert adapter.exists("key.txt")

    adapter.delete_object("key.txt")
    assert not adapter.exists("key.txt")


def test_exists_false_for_missing_key(tmp_path):
    adapter = LocalStorageAdapter(root_dir=tmp_path / "lake")
    assert not adapter.exists("nonexistent.txt")
