# Confidential Inference Provider

An OpenAI-compatible inference API that runs open models inside hardware-protected virtual machines. The client checks cryptographic proof of what is running *before* it sends a prompt, so users do not have to trust the operator not to look.

> **Not ready for private data.** On a laptop, attestation is **simulated** and gives no real privacy. On Google Cloud the project runs on real AMD SEV-SNP and Intel TDX machines, but no release has been published to a public log yet.

The roadmap, design decisions, test results and costs are in [milestones.md](milestones.md).

## How it works

1. The model server runs in a **confidential VM**. The CPU encrypts the VM's memory, so the host machine and its administrators see only ciphertext.
2. The CPU **measures** (hashes) what was loaded and signs a report with a key that chains to AMD or Intel.
3. The VM creates its own TLS key and puts that key's hash inside the signed report.
4. The client checks the signature, the measurement and the TLS key. If anything differs, it sends nothing.

```text
client (cmd/chat)  --verified TLS-->  [ confidential VM:  shim (Go)  -->  engine ]
```

The engine is either llama.cpp or our own, `minillm` (Python and PyTorch). Both serve the same local HTTP interface, so the rest of the system does not change when you swap them.

## Quick start on a laptop

The commands below were written for macOS. You need Go 1.27.5 or newer, llama.cpp, and about 1.1 GB of disk for the model.

```sh
brew install go llama.cpp
git clone https://github.com/saksham-dev0/argmax-engine.git
cd argmax-engine
```

Run each of these in its own terminal:

```sh
make engine                 # terminal 1: downloads the model on first run, then serves it
make shim                   # terminal 2: starts the shim with simulated attestation
make chat PROMPT="Hello"    # terminal 3: verifies the shim, then sends the prompt
```

`make chat` prints a warning that the attestation is simulated, then the result of the checks, then the reply. If a check fails, it prints `REFUSED`, the reason, and `Nothing was sent.`

### Use our own engine

This needs Python 3.13 and about 1 GB more disk for its model.

```sh
make minillm-deps           # once: creates engine/.venv and installs the dependencies
make minillm                # terminal 1, instead of `make engine`
```

Then run `make shim` and `make chat` as before.

## Commands

| Command | What it does |
|---|---|
| `make build` | Builds the Go programs into `bin/` |
| `make engine` | Serves Qwen2.5 1.5B with llama.cpp on port 8080 |
| `make minillm` | Serves Qwen2.5 0.5B with our own engine on port 8080 |
| `make shim` | Starts the shim on port 8443, with simulated attestation |
| `make chat PROMPT="..."` | Verifies the shim and sends one prompt |
| `make next PROMPT="..."` | Shows the most likely next tokens, using our own engine |
| `make bench-minillm` | Measures speed with 1 to 16 users, while `make minillm` is running |
| `make test` | Runs the Go checks and tests, including the attack tests |
| `make test-minillm` | Runs the Python tests, including the comparison with Hugging Face |
| `make model`, `make hf-model` | Only download the model for llama.cpp or for our own engine |

### Call the client directly

```sh
make build
./bin/chat -url https://127.0.0.1:8443 -measurement <expected hex> "Your prompt"
```

Add `-allow-simulated` for a shim started with `make shim`. Run any program in `bin/` with `-h` to see its options.

Get the expected measurement from a source you trust, such as your own build. Do not take it from the server you are checking.

### API

The shim serves only these paths:

| Path | Purpose |
|---|---|
| `GET /.well-known/attestation?nonce=...` | The signed report |
| `GET /v1/models` | The available model |
| `POST /v1/chat/completions` | OpenAI-style chat, with streaming |

An ordinary OpenAI client can talk to these paths, but it does **not** verify the attestation. Only our client does.

## Run on real hardware

These scripts use Google Cloud. You need the `gcloud` tool, logged in, with a project that has billing on.

> **These commands cost money** until you run `down`. As a safety net, Google deletes the VMs after 4 hours (change this with `MAX_HOURS`). Disks and images made by `tdx.sh` are only removed by `down`.

### AMD SEV-SNP

Starts one confidential and one ordinary VM, about $0.20 per hour together.

```sh
deploy/gcp.sh up       # creates both VMs
deploy/gcp.sh setup    # installs our engine and the shim on both
deploy/gcp.sh check    # accepts the confidential VM, refuses the ordinary one
deploy/gcp.sh down     # deletes both VMs
```

### Intel TDX, with our own image

Uses a VM that builds the image and a confidential VM that runs it, about $0.22 per hour each.

```sh
deploy/tdx.sh builder    # creates the VM that builds the image
deploy/tdx.sh build      # builds the image, about 10 minutes the first time
deploy/tdx.sh boot       # starts a confidential VM from it
deploy/tdx.sh check      # chats with it, only if it runs exactly that image
deploy/tdx.sh tamper     # optional: changes single bytes and confirms nothing works
deploy/tdx.sh down       # deletes everything
```

`tamper` starts several more VMs while it runs, so it costs more than the other steps.

To build the image without Google Cloud, run `image/build.sh` on an x86-64 Linux machine with Docker and about 15 GB of free disk. The results go to `image/out`.

## Project layout

```text
attest/          report format, verifier, AMD SEV-SNP, Intel TDX and simulated signers
enclave/         the shim's server: TLS, attestation, and forwarding to the engine
client/          verifying HTTP transport
measure/         works out what a TDX VM will report from the image files
dhcp/            the small network client inside the image
image/           kernel options, pinned inputs and the reproducible build
cmd/shim/        shim program
cmd/chat/        command-line client
cmd/measure/     prints the measurement clients should expect
cmd/init/        first process of the image: starts the engine and the shim
engine/          our own engine, minillm
deploy/          scripts for the Google Cloud tests
```

## What it does not protect against

Network metadata such as IP addresses and timing, side channels, denial of service, compromised client devices, and flaws in the AMD or Intel hardware itself. Researchers with physical access have broken these protections ([tee.fail](https://tee.fail)). See [milestones.md](milestones.md#what-we-protect-against) for the full list of threats and defences.

## Contributing

1. Read [milestones.md](milestones.md) to see what is done and what comes next. For a large change, open an issue first.
2. Fork the repository and create a branch from `main`.
3. Make your change, with tests. For Go code, run `gofmt` on the files you changed.
4. Run `make test`. If you changed `engine/`, also run `make test-minillm`. Run `make hf-model` once before that, because the tests that need the real model are skipped without it.
5. Open a pull request that says what changed and how you tested it.

Rules for changes to the security code:

- **Fail closed.** If a check cannot be completed, the client must refuse and send nothing.
- **Test the attack.** A new check needs a test that shows the bad case is refused and that no prompt was sent.
- **Never accept simulated attestation by default.** It must always need an explicit flag.
- **Never log prompts or replies.**
- **Do not write your own cryptography.** Use the existing libraries.
- **Keep the image reproducible.** Pin every new input by hash in `image/sources.lock`.

Do not commit models, keys, or anything in `.dev/`.
