.PHONY: grpc-build docker-build docker-build-minimal docker-run docker-run-minimal docker-stop docker-logs docker-clean docker-rebuild docker-compare-sizes

grpc-build:
	python -m grpc_tools.protoc -I=proto/word_aligner --python_out=. --grpc_python_out=. --pyi_out=. proto/word_aligner/word_aligner.proto

docker-build:
	docker build -t nimyab/word-aligner-v2:latest .