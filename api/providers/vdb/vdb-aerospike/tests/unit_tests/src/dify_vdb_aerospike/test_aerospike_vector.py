import copy
import threading
from types import SimpleNamespace

import dify_vdb_aerospike.aerospike_vector as vector_module
import pytest
from dify_vdb_aerospike.aerospike_vector import (
    DIMENSION_BIN,
    FLOAT32_MAX,
    INDEX_FIELDS,
    PUSHDOWN_TOP_K_CAP,
    AerospikeVector,
    _validate_threshold,
    _validate_top_k,
    _validate_vector,
)
from dify_vdb_aerospike.config import load_config

from core.rag.models.document import Document


@pytest.fixture
def adapter():
    return AerospikeVector("test-offline", dataset_id="dataset-offline", config=load_config({}))


def test_dataset_id_scopes_keys_and_bins(adapter):
    assert adapter.dataset_id == "dataset-offline"
    assert adapter._pk("x") == "dataset-offline:x"
    shared = AerospikeVector("test-offline", dataset_id="other-dataset", config=load_config({}))
    assert shared.collection_name == adapter.collection_name
    assert shared._pk("x") != adapter._pk("x")


def test_only_dataset_id_secondary_index():
    assert INDEX_FIELDS == ("dataset_id",)


def test_dimension_metadata_bin_fits_aerospike_limit():
    assert len(DIMENSION_BIN.encode()) <= 15


def test_type_and_unsupported_fulltext(adapter):
    assert adapter.get_type() == "aerospike"
    assert adapter.search_by_full_text("anything") == []


def test_prepare_preserves_pairing_and_inputs(adapter):
    docs = [
        Document(page_content="A", metadata={"doc_id": "a"}),
        Document(page_content="B", metadata={"doc_id": "b", "document_id": "parent"}),
    ]
    vectors = [[1.0, 0.0], [0.0, 1.0]]
    before = copy.deepcopy((docs, vectors))
    items = adapter._prepare(docs, vectors)
    assert [(key, bins["page_content"], bins["vector"]) for key, bins in items] == [
        ("a", "A", [1.0, 0.0]),
        ("b", "B", [0.0, 1.0]),
    ]
    assert all(bins["dataset_id"] == "dataset-offline" for _, bins in items)
    assert "document_id" not in items[0][1]
    assert items[1][1]["document_id"] == "parent"
    assert (docs, vectors) == before


def test_duplicate_ids_last_wins(adapter):
    docs = [Document(page_content=value, metadata={"doc_id": "dup"}) for value in ("first", "last")]
    assert [(key, bins["page_content"]) for key, bins in adapter._prepare(docs, [[1.0], [2.0]])] == [("dup", "last")]


@pytest.mark.parametrize("doc_id", [None, "", 123, ["x"]])
def test_invalid_doc_ids(adapter, doc_id):
    with pytest.raises(ValueError, match="embedding|doc_id|documents|top_k|score_threshold"):
        adapter.add_texts([Document(page_content="text", metadata={"doc_id": doc_id})], [[1.0]])


def test_count_and_dimension_mismatch(adapter):
    docs = [Document(page_content="text", metadata={"doc_id": str(i)}) for i in range(2)]
    with pytest.raises(ValueError, match="embedding|doc_id|documents|top_k|score_threshold"):
        adapter.add_texts(docs, [[1.0]])
    with pytest.raises(ValueError, match="embedding|doc_id|documents|top_k|score_threshold"):
        adapter.add_texts(docs, [[1.0], [1.0, 2.0]])


@pytest.mark.parametrize("vector", [[], [0.0, 0.0], [float("nan")], [float("inf")], [True], ["1"]])
def test_invalid_vectors(vector):
    with pytest.raises(ValueError, match="embedding|doc_id|documents|top_k|score_threshold"):
        _validate_vector(vector)


@pytest.mark.parametrize("vector", [[1e100], [3.5e38], [-3.5e38], [10**400]])
def test_out_of_float32_range_vectors(vector):
    with pytest.raises(ValueError, match="float32"):
        _validate_vector(vector)


def test_float32_max_boundary_accepted():
    assert _validate_vector([FLOAT32_MAX, 1.0]) == 2


class _FakeInsertSegment:
    def __init__(self, session, key):
        self._session = session
        self._key = key
        self._bins = {}

    def put(self, bins):
        self._bins.update(bins)
        return self

    def execute(self):
        self._session.insert_record(self._key, self._bins)
        return []


class _FakeDeleteSegment:
    def __init__(self, session, keys):
        self._session = session
        self._keys = keys

    def execute(self):
        from aerospike_sdk import ResultCode

        rows = []
        for key in self._keys:
            existed = self._session.delete_record(key)
            rows.append(
                SimpleNamespace(
                    is_ok=existed,
                    result_code=ResultCode.OK if existed else ResultCode.KEY_NOT_FOUND_ERROR,
                    key=key,
                    exception=None,
                    server_message=None,
                    in_doubt=False,
                )
            )
        return rows


class _FakePrimaryKeyQuery:
    """Primary-key-backed query stand-in used to prove writes never need it."""

    def __init__(self, session, dataset):
        self._session = session
        self._dataset = dataset

    def filter(self, *_args):
        return self

    def where(self, *_args):
        return self

    def bins(self, *_args):
        return self

    def limit(self, *_args):
        return self

    def records_per_second(self, *_args):
        return self

    def execute(self):
        rows = []
        for key, bins in self._session.records_snapshot():
            if key.namespace == self._dataset.namespace and key.set_name == self._dataset.set_name:
                record = SimpleNamespace(bins=dict(bins), key=SimpleNamespace(value=key.value))
                rows.append(SimpleNamespace(is_ok=True, record=record))
        return _FakeStream(rows)


class _FakeBatchWriteClient:
    def __init__(self, session):
        self._session = session
        self.calls = []
        self.failures_remaining = 0

    def batch_write_blocking(self, keys, bins_list, *, batch_policy, write_policy):
        from aerospike_sdk import ResultCode

        self.calls.append((keys, bins_list))
        if self.failures_remaining:
            self.failures_remaining -= 1
            return [
                SimpleNamespace(result_code=ResultCode.KEY_BUSY, server_message="injected failure", in_doubt=False)
                for _ in keys
            ]
        self._session.replace_records(keys, bins_list)
        return [SimpleNamespace(result_code=ResultCode.OK, server_message=None, in_doubt=False) for _ in keys]


class _FakePrimaryKeySession:
    """In-memory primary-key store with create-only insert semantics.

    The query method is deliberately unnecessary for writes: tests count its
    use rather than letting write correctness depend on it.
    """

    def __init__(self):
        from aerospike_sdk import Behavior

        self._behavior = Behavior.DEFAULT.derive_with_changes("unit-test", send_key=True)
        self.batch_client = _FakeBatchWriteClient(self)
        self.client = SimpleNamespace(underlying_client=self.batch_client)
        self.query_calls = 0
        self._records = {}
        self._lock = threading.Lock()

    @staticmethod
    def _key_id(key):
        return (key.namespace, key.set_name, key.value)

    def records_snapshot(self):
        with self._lock:
            return [
                (SimpleNamespace(namespace=key[0], set_name=key[1], value=key[2]), dict(bins))
                for key, bins in self._records.items()
            ]

    def replace_records(self, keys, bins_list):
        with self._lock:
            for key, bins in zip(keys, bins_list, strict=True):
                self._records[self._key_id(key)] = dict(bins)

    def insert_record(self, key, bins):
        from aerospike_sdk import ResultCode
        from aerospike_sdk.exceptions import RecordExistsError

        with self._lock:
            key_id = self._key_id(key)
            if key_id in self._records:
                raise RecordExistsError("record exists", result_code=ResultCode.KEY_EXISTS_ERROR)
            self._records[key_id] = dict(bins)

    def delete_record(self, key):
        with self._lock:
            return self._records.pop(self._key_id(key), None) is not None

    def get(self, key, bins=None):
        from aerospike_sdk import ResultCode
        from aerospike_sdk.exceptions import RecordNotFoundError

        with self._lock:
            stored = self._records.get(self._key_id(key))
            if stored is None:
                raise RecordNotFoundError("not found", result_code=ResultCode.KEY_NOT_FOUND_ERROR)
            selected = {name: stored[name] for name in bins if name in stored} if bins is not None else dict(stored)
        return SimpleNamespace(bins=selected)

    def insert(self, key):
        return _FakeInsertSegment(self, key)

    def delete(self, *keys):
        return _FakeDeleteSegment(self, keys)

    def query(self, _dataset):
        self.query_calls += 1
        return _FakePrimaryKeyQuery(self, _dataset)


@pytest.fixture
def primary_key_session(monkeypatch):
    session = _FakePrimaryKeySession()
    monkeypatch.setattr(vector_module, "get_session", lambda _config: session)
    monkeypatch.setattr(vector_module, "indexes_ready", lambda _config: True)
    return session


def test_add_texts_declares_dimension_without_secondary_index_query(adapter, primary_key_session):
    assert adapter.add_texts([Document(page_content="text", metadata={"doc_id": "a"})], [[1.0, 0.0]]) == ["a"]
    assert primary_key_session.query_calls == 0
    assert len(primary_key_session.batch_client.calls) == 1


def _doc(doc_id, content="text"):
    return Document(page_content=content, metadata={"doc_id": doc_id})


def test_dimension_declaration_shared_across_adapter_instances(adapter, primary_key_session):
    assert adapter.add_texts([_doc("a")], [[1.0, 0.0]]) == ["a"]
    other = AerospikeVector("test-offline", dataset_id="dataset-offline", config=load_config({}))
    write_calls = len(primary_key_session.batch_client.calls)
    with pytest.raises(ValueError, match="embedding dimension 3 does not match the 2 declared"):
        other.add_texts([_doc("b")], [[1.0, 0.0, 0.0]])
    assert len(primary_key_session.batch_client.calls) == write_calls
    assert primary_key_session.query_calls == 0


def test_failed_first_vector_write_leaves_dimension_declared(adapter, primary_key_session):
    primary_key_session.batch_client.failures_remaining = 1
    with pytest.raises(Exception, match="batch write failed"):
        adapter.add_texts([_doc("a")], [[1.0, 0.0]])
    write_calls = len(primary_key_session.batch_client.calls)
    with pytest.raises(ValueError, match="embedding dimension 3 does not match the 2 declared"):
        adapter.add_texts([_doc("b")], [[1.0, 0.0, 0.0]])
    assert len(primary_key_session.batch_client.calls) == write_calls


def test_concurrent_first_writes_claim_one_dimension(adapter, primary_key_session):
    from concurrent.futures import ThreadPoolExecutor

    other = AerospikeVector("test-offline", dataset_id="dataset-offline", config=load_config({}))

    def write(target, doc_id, dimension):
        try:
            return ("ok", target.add_texts([_doc(doc_id)], [[1.0] * dimension]))
        except ValueError as exc:
            return ("rejected", str(exc))

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda args: write(*args), [(adapter, "two", 2), (other, "three", 3)]))
    assert sorted(result[0] for result in results) == ["ok", "rejected"]
    assert len(primary_key_session.batch_client.calls) == 1


def test_dimension_declaration_scopes_to_vector_set(adapter, primary_key_session):
    assert adapter.add_texts([_doc("a")], [[1.0, 0.0]]) == ["a"]
    other_set = AerospikeVector(
        "test-offline",
        dataset_id="dataset-offline",
        config=load_config({"AEROSPIKE_SET": "other_vectors"}),
    )
    assert other_set.add_texts([_doc("b")], [[1.0, 0.0, 0.0]]) == ["b"]


def test_delete_resets_declared_dimension(adapter, primary_key_session):
    assert adapter.add_texts([_doc("a")], [[1.0, 0.0]]) == ["a"]
    adapter.delete()
    assert primary_key_session.records_snapshot() == []
    assert adapter.add_texts([_doc("b")], [[1.0, 0.0, 0.0]]) == ["b"]


@pytest.mark.parametrize("top_k", [0, -1, 2.5, "4", True])
def test_invalid_topk(top_k):
    with pytest.raises(ValueError, match="embedding|doc_id|documents|top_k|score_threshold"):
        _validate_top_k(top_k)


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), float("-inf")])
def test_invalid_threshold_nonfinite(threshold):
    with pytest.raises(ValueError, match="embedding|doc_id|documents|top_k|score_threshold"):
        _validate_threshold(threshold)


@pytest.mark.parametrize("threshold", [True, "high", object()])
def test_invalid_threshold_type(threshold):
    with pytest.raises(TypeError):
        _validate_threshold(threshold)


def test_score_conversion_does_not_mutate_metadata():
    bins = {"page_content": "content", "metadata": {"doc_id": "id", "score": "stored"}}
    hit = AerospikeVector._to_document(bins, -0.5)
    assert hit.page_content == "content"
    assert hit.metadata == {"doc_id": "id", "score": -0.5}
    assert bins["metadata"]["score"] == "stored"


class _FakeStream:
    """Stand-in for the SDK record stream: iterable once and records how many
    times ``close()`` ran."""

    def __init__(self, rows):
        self._rows = rows
        self.close_calls = 0

    def __iter__(self):
        return iter(self._rows)

    def close(self):
        self.close_calls += 1


class _FakeQuery:
    """Query stand-in: every chained builder returns self so tests can stub
    any query shape; ``execute()`` hands out the preset stream."""

    def __init__(self, stream):
        self._stream = stream

    def execute(self):
        return self._stream

    def bins(self, *_args):
        return self

    def limit(self, *_args):
        return self

    def order_by(self, *_args):
        return self

    def top_k(self, *_args):
        return self

    def with_op_projection(self, *_args):
        return self


def _ok_row(bins=None, key="pk"):
    record = SimpleNamespace(bins=bins or {}, key=SimpleNamespace(value=key))
    return SimpleNamespace(is_ok=True, record=record)


def _failed_row():
    def _raise():
        raise RuntimeError("row failed")

    return SimpleNamespace(is_ok=False, record=None, or_raise=_raise)


def _stub_query(monkeypatch, adapter, rows):
    stream = _FakeStream(rows)
    query = _FakeQuery(stream)
    monkeypatch.setattr(adapter, "_scoped_query", lambda *_exprs: query)
    return stream


def test_pushdown_search_closes_stream(monkeypatch, adapter):
    rows = [_ok_row({"score": 0.9, "page_content": "a"}), _ok_row({"score": 0.1, "page_content": "b"})]
    stream = _stub_query(monkeypatch, adapter, rows)
    scored = adapter._scored_candidates([1.0], [], 2)
    assert [score for score, _ in scored] == [0.9, 0.1]
    assert stream.close_calls == 1


def test_stream_top_k_cap_failure_closes_stream(monkeypatch):
    config = load_config({"AEROSPIKE_MAX_CANDIDATES": "2"})
    adapter = AerospikeVector("test-offline", dataset_id="dataset-offline", config=config)
    stream = _stub_query(monkeypatch, adapter, [_ok_row({"score": 0.5}) for _ in range(4)])
    with pytest.raises(RuntimeError, match="AEROSPIKE_MAX_CANDIDATES"):
        adapter._scored_candidates([1.0], [], PUSHDOWN_TOP_K_CAP + 1)
    assert stream.close_calls == 1


def test_delete_closes_stream_when_delete_keys_fails(monkeypatch, adapter):
    stream = _stub_query(monkeypatch, adapter, [_ok_row(key=f"pk{i}") for i in range(501)])

    def _failing_delete(_pks):
        raise RuntimeError("delete chunk failed")

    monkeypatch.setattr(adapter, "_delete_keys", _failing_delete)
    with pytest.raises(RuntimeError, match="delete chunk failed"):
        adapter.delete()
    assert stream.close_calls == 1


def test_failed_row_raises_and_closes_stream(monkeypatch, adapter):
    stream = _stub_query(monkeypatch, adapter, [_ok_row(), _failed_row()])
    with pytest.raises(RuntimeError, match="row failed"):
        adapter._pks_where()
    assert stream.close_calls == 1


def _missing_index_error():
    from aerospike_sdk import ResultCode
    from aerospike_sdk.exceptions import IndexNotFoundError

    return IndexNotFoundError("index not found", result_code=ResultCode.INDEX_NOT_FOUND)


def _missing_index_row():
    """A failed row the way an in-stream missing-index failure surfaces."""

    def _raise():
        raise _missing_index_error()

    return SimpleNamespace(is_ok=False, record=None, or_raise=_raise)


class _ScriptedQuery:
    """Query stand-in whose ``execute()`` pops scripted attempts in order:
    a list of rows yields a fresh ``_FakeStream``; an exception raises at
    execute time. Builder chaining returns self, mirroring ``_FakeQuery``."""

    def __init__(self, attempts):
        self._attempts = list(attempts)
        self.streams = []
        self.execute_calls = 0

    def execute(self):
        self.execute_calls += 1
        attempt = self._attempts.pop(0)
        if isinstance(attempt, Exception):
            raise attempt
        stream = _FakeStream(attempt)
        self.streams.append(stream)
        return stream

    def bins(self, *_args):
        return self

    def limit(self, *_args):
        return self

    def order_by(self, *_args):
        return self

    def top_k(self, *_args):
        return self

    def with_op_projection(self, *_args):
        return self


def _stub_scripted_query(monkeypatch, adapter, attempts):
    query = _ScriptedQuery(attempts)
    monkeypatch.setattr(adapter, "_scoped_query", lambda *_exprs: query)
    return query


@pytest.fixture
def ensure_spy(monkeypatch, adapter):
    """Record index-bootstrap runs without touching a real server."""
    calls = []
    monkeypatch.setattr(adapter, "_ensure_indexes_once", lambda: calls.append(1))
    return calls


def test_missing_index_in_stream_recovers_and_retries(monkeypatch, adapter, ensure_spy):
    """A scoped query failing with IndexNotFound must rebuild the indexes and
    retry once, not surface the failure: the readiness cache can go stale when
    the server loses its indexes behind a live connection."""
    query = _stub_scripted_query(monkeypatch, adapter, [[_missing_index_row()], [_ok_row(key="pk1")]])
    assert adapter._pks_where() == ["pk1"]
    assert query.execute_calls == 2
    assert len(ensure_spy) == 1
    assert all(stream.close_calls == 1 for stream in query.streams)


def test_missing_index_at_execute_time_recovers(monkeypatch, adapter, ensure_spy):
    query = _stub_scripted_query(monkeypatch, adapter, [_missing_index_error(), [_ok_row(key="pk1")]])
    assert adapter._pks_where() == ["pk1"]
    assert query.execute_calls == 2
    assert len(ensure_spy) == 1


def test_missing_index_search_recovers(monkeypatch, adapter, ensure_spy):
    rows = [_ok_row({"score": 0.9, "page_content": "a"})]
    query = _stub_scripted_query(monkeypatch, adapter, [_missing_index_error(), rows])
    scored = adapter._scored_candidates([1.0], [], 2)
    assert [score for score, _ in scored] == [0.9]
    assert query.execute_calls == 2
    assert len(ensure_spy) == 1


def test_missing_index_delete_recovers(monkeypatch, adapter, ensure_spy):
    """delete() retries the whole scan after index recovery; retrying is safe
    because deletes are idempotent."""
    query = _stub_scripted_query(monkeypatch, adapter, [[_missing_index_row()], [_ok_row(key="dataset-offline:a")]])
    deleted = []
    monkeypatch.setattr(adapter, "_delete_keys", lambda pks: deleted.extend(pks))
    monkeypatch.setattr(adapter, "_delete_dimension_marker", lambda: None)
    adapter.delete()
    assert deleted == ["dataset-offline:a"]
    assert query.execute_calls == 2
    assert len(ensure_spy) == 1


def test_missing_index_retry_exhaustion_raises(monkeypatch, adapter, ensure_spy):
    """Recovery runs once: when the retry also fails, the error surfaces."""
    from aerospike_sdk.exceptions import IndexNotFoundError

    query = _stub_scripted_query(monkeypatch, adapter, [_missing_index_error(), _missing_index_error()])
    with pytest.raises(IndexNotFoundError):
        adapter._pks_where()
    assert query.execute_calls == 2
    assert len(ensure_spy) == 1


def test_non_index_error_is_not_retried(monkeypatch, adapter, ensure_spy):
    query = _stub_scripted_query(monkeypatch, adapter, [RuntimeError("boom")])
    with pytest.raises(RuntimeError, match="boom"):
        adapter._pks_where()
    assert query.execute_calls == 1
    assert ensure_spy == []
