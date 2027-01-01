"""Which Hub revision the model files come from (no network: hf_hub_download is replaced)."""

import importlib

import huggingface_hub
import pytest
from huggingface_hub.utils import LocalEntryNotFoundError, RevisionNotFoundError

import ketab_ocr
from ketab_ocr import ocr

convert = importlib.import_module("ketab_ocr.book.convert")  # the module, not book.convert the function


class FakeHub:
    """Records each request; ``missing`` revisions raise the given error."""

    def __init__(self, missing=None):
        self.calls = []
        self.missing = missing or {}

    def __call__(self, repo_id, filename, revision=None, **kwargs):
        self.calls.append((filename, revision))
        if revision in self.missing:
            error = self.missing[revision]
            raise error.__new__(error)  # their constructors want an HTTP response
        return f"/cache/{revision or 'main'}/{filename}"


@pytest.fixture
def hub(monkeypatch):
    def use(**kwargs):
        fake = FakeHub(**kwargs)
        monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake)
        return fake

    return use


def test_release_revision_is_the_package_tag():
    assert ocr.release_revision() == f"v{ketab_ocr.__version__}"


def test_default_is_the_release_tag(hub):
    fake = hub()
    assert ocr.hub_download("models/v11.onnx") == f"/cache/{ocr.release_revision()}/models/v11.onnx"
    assert fake.calls == [("models/v11.onnx", ocr.release_revision())]


@pytest.mark.parametrize("error", [RevisionNotFoundError, LocalEntryNotFoundError])
def test_no_tag_falls_back_to_main_with_a_warning(hub, error, caplog):
    fake = hub(missing={ocr.release_revision(): error})
    assert ocr.hub_download("models/v11.onnx") == "/cache/main/models/v11.onnx"
    assert fake.calls == [("models/v11.onnx", ocr.release_revision()), ("models/v11.onnx", None)]
    assert [r.levelname for r in caplog.records] == ["WARNING"]
    assert ocr.release_revision() in caplog.text and "main" in caplog.text


def test_tag_found_logs_nothing(hub, caplog):
    hub()
    ocr.hub_download("models/v11.onnx")
    assert not caplog.records


def test_asked_revision_has_no_fallback(hub):
    fake = hub(missing={"v1.2.0": RevisionNotFoundError})
    with pytest.raises(RevisionNotFoundError):
        ocr.hub_download("models/v11.onnx", revision="v1.2.0")
    assert fake.calls == [("models/v11.onnx", "v1.2.0")]


def test_from_hub_gets_every_file_at_one_revision(hub, monkeypatch):
    fake = hub()
    monkeypatch.setattr(ocr.KetabOCR, "__init__", lambda self, model_path, **kwargs: None)
    ocr.KetabOCR.from_hub(revision="0ceafb03")
    assert {revision for _, revision in fake.calls} == {"0ceafb03"}
    assert [name for name, _ in fake.calls] == ["config.json", ocr.LINE_FINDER, "models/v11.onnx"]


def test_load_models_gets_every_file_at_one_revision(hub, monkeypatch):
    fake = hub()
    for name in ["KetabOCR", "TextLineDetector", "LayoutDetector", "CoupletModel", "EnglishReader", "TableModel"]:
        monkeypatch.setattr(convert, name, lambda *args, **kwargs: None)
    convert.load_models(revision="v1.7.0")
    assert {revision for _, revision in fake.calls} == {"v1.7.0"}
    assert {name for name, _ in fake.calls} == {"config.json", "models/v11.onnx", *convert.BOOK_MODELS.values()}


@pytest.mark.parametrize("version", ["v10", "v3"])
def test_older_readers_stay_selectable(hub, monkeypatch, version):
    fake = hub()
    monkeypatch.setattr(ocr.KetabOCR, "__init__", lambda self, model_path, **kwargs: None)
    ocr.KetabOCR.from_hub(version)
    assert (f"models/{version}.onnx", ocr.release_revision()) in fake.calls
    assert not [name for name, _ in fake.calls if name == f"models/{ocr.DEFAULT_VERSION}.onnx"]
