"""Pinned NER model source: renamed repository and legacy cache compatibility."""

import pytest

from ko_pii_guard.ner import MODELS, _load_first_available, accepted_model_ids


def test_default_model_uses_renamed_repository_at_same_revision():
    assert MODELS["e5"] == ("Prakani-Harness/korean-pii-e5-base",
                            "a308c54b4407819624a5661e31e162a269f39818")


def test_renamed_model_accepts_its_previous_repository_id():
    assert accepted_model_ids("Prakani-Harness/korean-pii-e5-base") == (
        "Prakani-Harness/korean-pii-e5-base", "FrameByFrame/korean-pii-e5-base")
    assert accepted_model_ids("kiyuyeon/pii-ner-kcelectra") == ("kiyuyeon/pii-ner-kcelectra",)


def test_offline_load_falls_back_to_cache_saved_under_previous_id():
    tried = []

    def loader(source):
        tried.append(source)
        if source != "FrameByFrame/korean-pii-e5-base":
            raise OSError("not in local cache")
        return "model"

    assert _load_first_available(
        accepted_model_ids("Prakani-Harness/korean-pii-e5-base"), loader
    ) == ("FrameByFrame/korean-pii-e5-base", "model")
    assert tried == ["Prakani-Harness/korean-pii-e5-base", "FrameByFrame/korean-pii-e5-base"]


def test_offline_load_reports_the_current_id_error_when_no_cache_exists():
    def loader(source):
        raise OSError(f"missing {source}")

    with pytest.raises(OSError, match="missing Prakani-Harness"):
        _load_first_available(accepted_model_ids("Prakani-Harness/korean-pii-e5-base"), loader)


def test_model_loads_in_float32_regardless_of_checkpoint_dtype(monkeypatch):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from ko_pii_guard.ner import KoreanNER

    captured = {}

    class Stop(Exception):
        pass

    def fake_model(source, **kwargs):
        captured.update(kwargs)
        raise Stop

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        lambda source, **kwargs: object())
    monkeypatch.setattr(transformers.AutoModelForTokenClassification, "from_pretrained",
                        fake_model)
    with pytest.raises(Stop):
        KoreanNER.from_pretrained()
    assert captured["dtype"] is torch.float32
