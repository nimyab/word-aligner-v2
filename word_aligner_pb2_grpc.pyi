"""Type stubs for word_aligner_pb2_grpc.py"""
import grpc
from word_aligner_pb2 import AlignRequest, AlignResponse

class AlignmentServiceServicer:
    def Align(
        self,
        request: AlignRequest,
        context: grpc.ServicerContext
    ) -> AlignResponse: ...

def add_AlignmentServiceServicer_to_server(
    servicer: AlignmentServiceServicer,
    server: grpc.Server
) -> None: ...

class AlignmentServiceStub:
    def __init__(self, channel: grpc.Channel) -> None: ...

    def Align(
        self,
        request: AlignRequest,
        timeout: float = ...,
        metadata: grpc.aio.Metadata = ...,
        credentials: grpc.CallCredentials = ...,
    ) -> AlignResponse: ...

