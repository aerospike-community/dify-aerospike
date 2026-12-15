from types import SimpleNamespace

import pytest
from dify_vdb_aerospike.config import load_config
from dify_vdb_aerospike.connection import close_all, get_session


@pytest.fixture(autouse=True)
def clean_connections():
    close_all()
    yield
    close_all()


class _FakeCluster:
    def __init__(self, *, vector=True, top_k=True):
        self.vector = vector
        self.top_k = top_k
        self.close_calls = 0
        self.session_behavior = None
        self.session = SimpleNamespace()

    def supports_vector(self):
        return self.vector

    def supports_query_top_k(self):
        return self.top_k

    def create_session(self, behavior):
        self.session_behavior = behavior
        return self.session

    def close(self):
        self.close_calls += 1


class _FakeClusterDefinition:
    instances = []
    next_cluster = None

    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.tls_calls = []
        self.credentials = None
        self.cluster = type(self).next_cluster or _FakeCluster()
        type(self).next_cluster = None
        type(self).instances.append(self)

    def with_tls_config(self, **kwargs):
        self.tls_calls.append(kwargs)
        return self

    def with_native_credentials(self, user, password):
        self.credentials = (user, password)
        return self

    def connect(self):
        return self.cluster


@pytest.fixture
def cluster_definition(monkeypatch):
    _FakeClusterDefinition.instances = []
    _FakeClusterDefinition.next_cluster = None
    monkeypatch.setattr("aerospike_sdk.sync.ClusterDefinition", _FakeClusterDefinition)
    return _FakeClusterDefinition


def test_tls_config_uses_staged_keyword_api(cluster_definition):
    config = load_config(
        {
            "AEROSPIKE_TLS_ENABLED": "true",
            "AEROSPIKE_TLS_CA_FILE": "/ca.pem",
            "AEROSPIKE_TLS_NAME": "cluster-tls",
            "AEROSPIKE_TLS_CERT_FILE": "/client.pem",
            "AEROSPIKE_TLS_KEY_FILE": "/client.key",
        }
    )
    get_session(config)
    (definition,) = cluster_definition.instances
    assert definition.tls_calls == [
        {
            "tls_name": "cluster-tls",
            "ca_file": "/ca.pem",
            "client_cert_file": "/client.pem",
            "client_key_file": "/client.key",
        }
    ]


def test_tls_without_ca_file_passes_none_for_compiled_public_roots(cluster_definition):
    config = load_config({"AEROSPIKE_TLS_ENABLED": "true", "AEROSPIKE_TLS_NAME": "cluster-tls"})
    get_session(config)
    (definition,) = cluster_definition.instances
    assert definition.tls_calls[0]["ca_file"] is None
    assert definition.tls_calls[0]["tls_name"] == "cluster-tls"


def test_plaintext_connection_does_not_configure_tls(cluster_definition):
    get_session(load_config({}))
    (definition,) = cluster_definition.instances
    assert definition.tls_calls == []


def test_session_behavior_scopes_send_key_to_writes(cluster_definition):
    from aerospike_sdk.policy import Mode, OpKind, OpShape

    get_session(load_config({}))
    behavior = cluster_definition.instances[0].cluster.session_behavior
    write_batch = behavior.get_settings(OpKind.WRITE_RETRYABLE, OpShape.BATCH, Mode.AP)
    write_point = behavior.get_settings(OpKind.WRITE_RETRYABLE, OpShape.POINT, Mode.AP)
    non_retryable_point = behavior.get_settings(OpKind.WRITE_NON_RETRYABLE, OpShape.POINT, Mode.AP)
    read_point = behavior.get_settings(OpKind.READ, OpShape.POINT, Mode.AP)
    assert write_batch.send_key is True
    assert write_point.send_key is True
    assert non_retryable_point.send_key is True
    assert read_point.send_key is not True


@pytest.mark.parametrize(
    ("vector", "top_k", "missing"),
    [
        (False, True, "vector"),
        (True, False, "Top-K"),
        (False, False, "vector"),
    ],
)
def test_unsupported_cluster_fails_fast_closes_and_is_not_cached(cluster_definition, vector, top_k, missing):
    config = load_config({})
    for _ in range(2):
        cluster_definition.next_cluster = _FakeCluster(vector=vector, top_k=top_k)
        with pytest.raises(RuntimeError, match="Aerospike Server 8.2.1") as excinfo:
            get_session(config)
        definition = cluster_definition.instances[-1]
        assert missing in str(excinfo.value)
        assert definition.cluster.close_calls == 1
    assert len(cluster_definition.instances) == 2


def test_capability_failure_can_be_retried_after_upgrade(cluster_definition):
    config = load_config({})
    cluster_definition.next_cluster = _FakeCluster(vector=False, top_k=True)
    with pytest.raises(RuntimeError, match="vector"):
        get_session(config)

    cluster_definition.next_cluster = _FakeCluster(vector=True, top_k=True)
    session = get_session(config)
    second = cluster_definition.instances[-1]
    assert session is second.cluster.session
    assert second.cluster.close_calls == 0
    assert len(cluster_definition.instances) == 2


def test_credentials_still_use_native_auth(cluster_definition):
    config = load_config({"AEROSPIKE_USER": "user", "AEROSPIKE_PASSWORD": "secret"})
    get_session(config)
    assert cluster_definition.instances[0].credentials == ("user", "secret")
