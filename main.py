import grpc
from concurrent import futures
import word_aligner_pb2_grpc
from word_aligner_pb2 import AlignResponse
from word_aligner import Aligner
import signal
import sys

aligner = Aligner()


class AlignmentServiceServicer(word_aligner_pb2_grpc.AlignmentServiceServicer):
    def Align(self, request, context):
        return AlignResponse(alignments=aligner.align(request.source_text, request.target_text))


def serve(address: str):
    server = grpc.server(futures.ThreadPoolExecutor())
    word_aligner_pb2_grpc.add_AlignmentServiceServicer_to_server(
        AlignmentServiceServicer(), server
    )
    server.add_insecure_port(address)
    server.start()
    print('Starting server on {}'.format(address))

    def handle_sigint(sig, frame):
        print("Stopping server...")
        server.stop(grace=5)
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_sigint)

    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        print('Stopping server...')
        server.stop(0)


if __name__ == '__main__':
    serve('[::]:50051')
