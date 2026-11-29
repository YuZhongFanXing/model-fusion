"""Real gRPC calls with the handler process main thread as the decision loop."""
import multiprocessing as mp
import threading

import grpc
import pytest

from mm_infer.grpc.main_thread_server import MainThreadServer


def _serve(connection):
    owner = None

    class Service:
        def Call(self, request, context):
            if request == b'fail':
                raise RuntimeError('deliberate handler failure')
            assert threading.current_thread() is threading.main_thread()
            owner.request_shutdown()
            return b'main-thread:' + request

    def register(servicer, server):
        server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler(
            'unit.Service', {'Call': grpc.unary_unary_rpc_method_handler(
                servicer.Call, request_deserializer=lambda value: value,
                response_serializer=lambda value: value)}),))

    owner = MainThreadServer(register, Service(), ('Call',))
    try:
        port = owner.start('127.0.0.1:0')
        connection.send(port)
        try:
            owner.wait_for_termination()
        except RuntimeError as exc:
            connection.send(('fatal', str(exc)))
        else:
            connection.send(('stopped',))
    finally:
        owner.stop(1)
        connection.close()


@pytest.mark.parametrize('payload', [b'hello', b'fail'])
def test_handler_runs_on_main_thread_and_fatal_errors_stop_owner(payload):
    context = mp.get_context('spawn')
    parent, child = context.Pipe()
    process = context.Process(target=_serve, args=(child,))
    process.start()
    child.close()
    try:
        assert parent.poll(15), 'server did not start'
        port = parent.recv()
        with grpc.insecure_channel(f'127.0.0.1:{port}') as channel:
            call = channel.unary_unary('/unit.Service/Call')
            if payload == b'fail':
                with pytest.raises(grpc.RpcError):
                    call(payload, timeout=10)
            else:
                assert call(payload, timeout=10) == b'main-thread:hello'
        assert parent.poll(10), 'server main loop did not stop'
        result = parent.recv()
        assert result == (('fatal', 'deliberate handler failure') if payload == b'fail' else ('stopped',))
        process.join(10)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join(5)
        parent.close()
