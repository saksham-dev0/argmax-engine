MODEL     := models/qwen2.5-1.5b-instruct-q4_k_m.gguf
MODEL_URL := https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf
MODEL_SHA := 6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e
PROMPT    ?= Say hello in one short sentence.

HF_MODEL  := models/Qwen2.5-0.5B-Instruct
HF_URL    := https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775
HF_SHA    := fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe
PY        := engine/.venv/bin/python

.PHONY: build shim-linux test model engine shim chat minillm-deps hf-model test-minillm next minillm bench-minillm

build:
	go build -o bin/ ./cmd/...

# The shim for the cloud VM (see deploy/gcp.sh)
shim-linux:
	CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -trimpath -o bin/linux-amd64/shim ./cmd/shim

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

# Our own engine (engine/minillm)
minillm-deps:
	python3.13 -m venv engine/.venv
	$(PY) -m pip install -q -r engine/requirements-dev.txt

hf-model: $(HF_MODEL)/model.safetensors

$(HF_MODEL)/model.safetensors:
	mkdir -p $(HF_MODEL)
	curl -fL --retry 3 --output-dir $(HF_MODEL) --remote-name-all $(HF_URL)/config.json $(HF_URL)/tokenizer.json
	curl -fL --retry 3 -o $@.part $(HF_URL)/model.safetensors
	echo "$(HF_SHA)  $@.part" | shasum -a 256 -c -
	mv $@.part $@

test-minillm:
	cd engine && .venv/bin/python -m pytest -q

# Terminal 1, instead of `make engine`: serve our own engine on the same port
minillm: hf-model
	cd engine && .venv/bin/python -m minillm.server --port 8080

# Measure a running `make minillm` with 1 to 16 simultaneous users
bench-minillm:
	python3 engine/bench.py

# Show the most likely next tokens for PROMPT
next: hf-model
	@cd engine && .venv/bin/python -m minillm "$(PROMPT)"
