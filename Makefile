MODEL     := models/qwen2.5-1.5b-instruct-q4_k_m.gguf
MODEL_URL := https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf
MODEL_SHA := 6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e
PROMPT    ?= Say hello in one short sentence.

.PHONY: build test model engine shim chat

build:
	go build -o bin/ ./cmd/...

test:
	go vet ./...
	go test -race ./...

model: $(MODEL)

$(MODEL):
	mkdir -p models
	curl -fL --retry 3 -o $@.part $(MODEL_URL)
	echo "$(MODEL_SHA)  $@.part" | shasum -a 256 -c -
	mv $@.part $@

# Terminal 1
engine: $(MODEL)
	llama-server --host 127.0.0.1 --port 8080 -c 4096 -m $(MODEL)

# Terminal 2
shim: build
	./bin/shim -simulate

# Terminal 3. The expected measurement is computed from the file, not asked of the server.
chat: build
	@./bin/chat -allow-simulated -measurement "$$(shasum -a 384 bin/shim | cut -d' ' -f1)" "$(PROMPT)"
