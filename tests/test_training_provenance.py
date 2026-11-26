from __future__ import annotations

import pytest
from types import SimpleNamespace

torch = pytest.importorskip("torch")


def test_module_state_hash_is_stable_and_changes_with_weights() -> None:
    from reviewguard.training.provenance import module_state_sha256

    module = torch.nn.Linear(2, 3)
    first = module_state_sha256(module)
    assert first == module_state_sha256(module)

    with torch.no_grad():
        module.weight[0, 0] += 0.1
    assert module_state_sha256(module) != first


def test_matched_initialization_digest_maps_shared_encoder_and_head() -> None:
    from reviewguard.training.provenance import matched_initialization_digests

    model = type("MatchedModel", (), {})()
    model.encoder = torch.nn.Linear(2, 2)
    model.head = torch.nn.Linear(2, 3)

    result = matched_initialization_digests(model, architecture="shared_encoder")

    assert set(result) == {"encoder", "head"}
    assert all(len(value) == 64 for value in result.values())


def test_legacy_architecture_does_not_claim_matched_initialization() -> None:
    from reviewguard.training.provenance import matched_initialization_digests

    assert matched_initialization_digests(object(), architecture="hf_sequence_classification") == {}


def test_matched_trainers_generate_identical_no_replacement_row_order() -> None:
    from reviewguard.training.multitask import MultitaskTrainingScaffold
    from reviewguard.training.provenance import record_order_sha256
    from reviewguard.training.single_task import SingleTaskTransformerTrainer

    rows = [
        {
            "source": "maide_up",
            "record_id": f"row-{index}",
            "text": f"review {index}",
            "sentiment_label": "positive" if index % 2 else "negative",
            "authenticity_label": "authentic" if index % 2 else "fake",
        }
        for index in range(13)
    ]
    mtl = object.__new__(MultitaskTrainingScaffold)
    mtl.config = SimpleNamespace(
        max_length=8,
        batch_size=4,
        random_state=11,
        train_sampler="shuffle",
    )
    mtl.tokenizer = object()

    single = object.__new__(SingleTaskTransformerTrainer)
    single.config = SimpleNamespace(max_length=8, batch_size=4, random_state=11)
    single.task = "sentiment"
    single.label_field = "sentiment_label"
    single.label_to_id = {"negative": 0, "neutral": 1, "positive": 2}
    single.tokenizer = object()

    mtl_loader = mtl._make_loader(rows, shuffle=True)
    single_loader = single._make_loader(rows, shuffle=True, include_labels=True)
    mtl_order = list(mtl_loader.sampler)
    single_order = list(single_loader.sampler)

    assert mtl_order == single_order
    assert sorted(mtl_order) == list(range(len(rows)))
    keys = [(rows[index]["source"], rows[index]["record_id"]) for index in mtl_order]
    assert record_order_sha256(keys) == record_order_sha256(
        (rows[index]["source"], rows[index]["record_id"]) for index in single_order
    )
