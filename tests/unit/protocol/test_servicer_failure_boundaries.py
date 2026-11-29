"""Only malformed input may become a normal RPC contract rejection."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mm_infer.grpc import servicer
from mm_infer.grpc.generated import domain_data_plane_pb2 as dpb


@pytest.mark.parametrize('operation', ['open', 'advance'])
@pytest.mark.parametrize('boundary', ['runtime', 'response'])
def test_internal_value_error_propagates_unchanged(monkeypatch, operation, boundary):
    failure = ValueError('internal converter invariant failed')
    runtime = Mock()
    service = servicer.DomainDataPlaneServicer(runtime)
    if operation == 'open':
        monkeypatch.setattr(servicer, 'validate_open_request_contract', Mock())
        if boundary == 'runtime':
            runtime.open_request.side_effect = failure
        else:
            monkeypatch.setattr(servicer, 'validate_open_response_contract', Mock(side_effect=failure))
        call = service.OpenRequest
        request = dpb.OpenDomainRequest(protocol_version=3, request_id='r', domain_id='d')
    else:
        monkeypatch.setattr(servicer, 'validate_advance_batch_contract', Mock())
        if boundary == 'runtime':
            runtime.advance_batch.side_effect = failure
        else:
            runtime.advance_batch.return_value = SimpleNamespace(step_results=[object()])
            monkeypatch.setattr(servicer, 'validate_step_result_contract', Mock(side_effect=failure))
        call = service.AdvanceBatch
        request = dpb.MainToDomainBatch(protocol_version=3, domain_id='d', batch_id=1)
    with pytest.raises(ValueError) as caught:
        call(request, None)
    assert caught.value is failure


@pytest.mark.parametrize('operation', ['open', 'advance'])
def test_invalid_wire_contract_is_rejected_before_runtime(operation):
    runtime = Mock()
    service = servicer.DomainDataPlaneServicer(runtime)
    if operation == 'open':
        result = service.OpenRequest(dpb.OpenDomainRequest(), None)
        assert not result.accepted
        runtime.open_request.assert_not_called()
    else:
        result = service.AdvanceBatch(dpb.MainToDomainBatch(), None)
        runtime.advance_batch.assert_not_called()
    assert result.error_code
