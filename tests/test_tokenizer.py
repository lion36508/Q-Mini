import hashlib

import pytest

from qmini.data import iter_training_text_records
from qmini.tokenizer import load_tokenizer, train_tokenizer


def _is_validation(text: str, fraction: float) -> bool:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / (2**64) < fraction


def test_local_byte_bpe_round_trip_and_no_overwrite(tmp_path):
    corpus = tmp_path / "corpus.txt"
    text = (
        "Q-Mini learns carefully. Namaste नमस्ते 🌌\n"
        "Small models need clean data."
    )
    corpus.write_text(
        text + "\n\nA second independent training document for the tokenizer.",
        encoding="utf-8",
    )
    output = tmp_path / "tokenizer.json"

    trained = train_tokenizer(
        [corpus], output, vocab_size=300, min_frequency=1,
        validation_fraction=0.02,
    )
    loaded = load_tokenizer(output)
    encoded = loaded.encode(text)
    assert encoded.ids
    assert loaded.decode(encoded.ids) == text
    assert trained.get_vocab_size() <= 300
    for token in ("<|system|>", "<|user|>", "<|assistant|>", "<|tool|>", "<|other|>", "<|end|>"):
        assert loaded.token_to_id(token) is not None

    with pytest.raises(FileExistsError):
        train_tokenizer([corpus], output, vocab_size=300, min_frequency=1)


def test_tokenizer_iterator_excludes_validation_and_duplicate_documents(tmp_path):
    train_doc = next(
        f"training source document {index} contains enough words and details"
        for index in range(100)
        if not _is_validation(
            f"training source document {index} contains enough words and details",
            0.49,
        )
    )
    valid_doc = next(
        f"held out validation document {index} contains unique held out material"
        for index in range(100)
        if _is_validation(
            f"held out validation document {index} contains unique held out material",
            0.49,
        )
    )
    corpus = tmp_path / "mixed.txt"
    corpus.write_text(
        train_doc + "\n\n" + valid_doc + "\n\n" + train_doc,
        encoding="utf-8",
    )
    rows = list(iter_training_text_records([corpus], valid_fraction=0.49))
    assert rows == [train_doc]
    assert valid_doc not in rows


def test_tokenizer_matches_rebalanced_prepare_split(tmp_path):
    from qmini.data import prepare_token_streams

    train_docs = []
    for index in range(100):
        text = f"training document {index} contains unique words for tokenizer split validation"
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        score = int.from_bytes(digest[:8], "big") / (2**64)
        if score >= 0.02:
            train_docs.append((digest, text))
        if len(train_docs) == 2:
            break
    assert len(train_docs) == 2
    # Both docs initially hash to train. Preparation moves the smallest digest to validation.
    expected_train = max(train_docs, key=lambda pair: pair[0])[1]
    source = tmp_path / "small-corpus.txt"
    source.write_text(train_docs[0][1] + "\n\n" + train_docs[1][1], encoding="utf-8")

    tokenizer_rows = list(iter_training_text_records([source], valid_fraction=0.02))
    assert tokenizer_rows == [expected_train]

    from qmini.tokenizer import train_tokenizer
    tokenizer_path = tmp_path / "small-tokenizer.json"
    train_tokenizer([source], tokenizer_path, vocab_size=300, min_frequency=1)
    report = prepare_token_streams(
        [source], tokenizer_path, tmp_path / "small-token-streams",
        valid_fraction=0.02, loss_mask_mode="all",
    )
    assert report["train_documents"] == 1
    assert report["valid_documents"] == 1

def test_tokenizer_refuses_empty_training_partition(tmp_path):
    validation_only = next(
        f"held out only document {index} must not be used for tokenizer training"
        for index in range(100)
        if _is_validation(
            f"held out only document {index} must not be used for tokenizer training",
            0.49,
        )
    )
    corpus = tmp_path / "validation.txt"
    corpus.write_text(validation_only, encoding="utf-8")
    with pytest.raises(ValueError, match="No unique training documents"):
        train_tokenizer(
            [corpus], tmp_path / "tokenizer.json",
            vocab_size=300, min_frequency=1, validation_fraction=0.49,
        )


def test_zero_validation_fraction_is_rejected_at_tokenizer_api_boundary(tmp_path):
    corpus = tmp_path / "zero-holdout.txt"
    corpus.write_text(
        "A first independent document for tokenizer fitting.\n\n"
        "A second independent document for tokenizer fitting.",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="greater than 0 and below 0.5"):
        train_tokenizer(
            [corpus],
            tmp_path / "tokenizer.json",
            vocab_size=300,
            min_frequency=1,
            validation_fraction=0.0,
        )


def test_tokenizer_iterator_can_resume_from_another_thread_with_jsonl_and_parquet(tmp_path):
    """The tokenizer library may consume a primed generator on a worker thread."""
    import json
    from concurrent.futures import ThreadPoolExecutor

    pyarrow = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    jsonl = tmp_path / "documents.jsonl"
    jsonl_rows = [
        {"text": f"JSONL document number {index} contains enough distinct words for training."}
        for index in range(8)
    ]
    jsonl.write_text(
        "\n".join(json.dumps(row) for row in jsonl_rows) + "\n",
        encoding="utf-8",
    )

    parquet = tmp_path / "documents.parquet"
    parquet_rows = [
        {"text": f"Parquet document number {index} contains separate useful training material."}
        for index in range(8)
    ]
    pq.write_table(pyarrow.Table.from_pylist(parquet_rows), parquet)

    # Prime on the main thread so the SQLite connection is created there.
    # Consume the rest on a worker thread, matching tokenizer-library behavior.
    iterator = iter_training_text_records(
        [jsonl, parquet], valid_fraction=0.1, near_duplicate_distance=0
    )
    first = next(iterator)
    assert first

    with ThreadPoolExecutor(max_workers=1) as executor:
        remainder = executor.submit(list, iterator).result(timeout=30)

    assert remainder
    assert len({first, *remainder}) == len([first, *remainder])


@pytest.mark.parametrize("mutation", ["replace", "add", "delete"])
def test_tokenizer_aborts_when_source_manifest_changes_after_provenance_capture(
    tmp_path, monkeypatch, mutation
):
    import qmini.tokenizer as tokenizer_module

    corpus_dir = tmp_path / "source"
    corpus_dir.mkdir()
    first = corpus_dir / "first.txt"
    second = corpus_dir / "second.txt"
    first.write_text(
        "First independent corpus document with enough words for BPE training.",
        encoding="utf-8",
    )
    second.write_text(
        "Second independent corpus document with different words for BPE training.",
        encoding="utf-8",
    )
    output = tmp_path / "tokenizer.json"
    original = tokenizer_module.build_source_provenance

    def capture_then_mutate(*args, **kwargs):
        result = original(*args, **kwargs)
        if mutation == "replace":
            first.write_text(
                "Replaced content after provenance capture with entirely new tokens.",
                encoding="utf-8",
            )
        elif mutation == "add":
            (corpus_dir / "added.txt").write_text(
                "A third independent document added after provenance capture.",
                encoding="utf-8",
            )
        else:
            second.unlink()
        return result

    monkeypatch.setattr(tokenizer_module, "build_source_provenance", capture_then_mutate)
    with pytest.raises(RuntimeError, match="changed|disappeared"):
        train_tokenizer(
            [corpus_dir],
            output,
            vocab_size=300,
            min_frequency=1,
            validation_fraction=0.25,
        )
    assert not output.exists()
    assert not output.with_name(output.name + ".qmini.json").exists()


def test_tokenizer_aborts_if_source_changes_while_lazy_iterator_is_consumed(
    tmp_path, monkeypatch
):
    import qmini.tokenizer as tokenizer_module

    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        "First independent source document with enough words to train a tokenizer."
        "\n\n"
        "Second independent source document with other words to train a tokenizer.",
        encoding="utf-8",
    )
    output = tmp_path / "tokenizer.json"
    original = tokenizer_module.iter_training_text_records

    def mutate_then_iter(paths, **kwargs):
        corpus.write_text(
            "Changed source text after pre-fit validation and before lazy iteration."
            "\n\n"
            "A second changed source document with different tokens.",
            encoding="utf-8",
        )
        yield from original(paths, **kwargs)

    monkeypatch.setattr(tokenizer_module, "iter_training_text_records", mutate_then_iter)
    with pytest.raises(RuntimeError, match="changed during tokenizer fitting"):
        train_tokenizer(
            [corpus],
            output,
            vocab_size=300,
            min_frequency=1,
            validation_fraction=0.25,
        )
    assert not output.exists()
    assert not output.with_name(output.name + ".qmini.json").exists()


def test_tokenizer_aborts_if_source_changes_before_artifact_publication(
    tmp_path, monkeypatch
):
    import qmini.tokenizer as tokenizer_module

    corpus = tmp_path / "publish-guard.txt"
    corpus.write_text(
        "A first independent training document with enough words for tokenizer fitting."
        "\\n\\n"
        "A second document contains other independent words for tokenizer fitting.",
        encoding="utf-8",
    )
    output = tmp_path / "publish-guard-tokenizer.json"
    original_dump = tokenizer_module.json.dump

    def mutate_after_manifest_dump(payload, handle, *args, **kwargs):
        result = original_dump(payload, handle, *args, **kwargs)
        corpus.write_text(
            "The source changed after BPE fitting but before tokenizer publication."
            "\\n\\n"
            "A second changed source document with a different vocabulary.",
            encoding="utf-8",
        )
        return result

    monkeypatch.setattr(tokenizer_module.json, "dump", mutate_after_manifest_dump)
    with pytest.raises(RuntimeError, match="changed before tokenizer artifact publication"):
        train_tokenizer(
            [corpus],
            output,
            vocab_size=300,
            min_frequency=1,
            validation_fraction=0.25,
        )
    assert not output.exists()
    assert not output.with_name(output.name + ".qmini.json").exists()
    assert not output.with_name(output.name + ".tmp").exists()
    assert not output.with_name(output.name + ".qmini.json.tmp").exists()
