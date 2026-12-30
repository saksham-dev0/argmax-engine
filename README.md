# Confidential Inference Provider (working title)

An OpenAI-compatible inference API that runs open models inside hardware-protected virtual machines. The client checks cryptographic proof of what is running *before* it sends a prompt, so users do not have to trust us not to look.

**Status:** Milestone 3 works, except that no release is published to Sigstore yet. The client on a laptop works out from our image files what an Intel TDX confidential VM must report, and sends a prompt only to a VM that reports exactly that. Running on a Mac still uses **simulated** attestation, which gives no real privacy. Our own engine has finished step E3 and is the engine inside the image.

## Try it

You need Go 1.27, llama.cpp (`brew install go llama.cpp`) and about 1.1 GB of disk for the model.

```sh
make engine                       # terminal 1: downloads the model on first run
make shim                         # terminal 2
make chat PROMPT="Hello"          # terminal 3
make test                         # all tests, including the attack tests
```

Our own engine, which needs Python 3.13 and another 1 GB for its model:

```sh
make minillm-deps                              # once
make minillm                                   # terminal 1, instead of `make engine`
make next PROMPT="The capital of France is"    # most likely next tokens
make bench-minillm                             # speed with 1 to 16 users (needs `make minillm`)
make test-minillm                              # includes the comparison with Hugging Face
```

On real AMD hardware, using two small Google Cloud VMs. You need the `gcloud` tool, logged in, with a project that has billing on:

```sh
deploy/gcp.sh up       # creates both VMs, about $0.20 per hour together
deploy/gcp.sh setup    # installs our engine and the shim on both
deploy/gcp.sh check    # accepts the confidential VM, refuses the ordinary one
deploy/gcp.sh down     # deletes both VMs; do this when finished
```

Our own image on Intel hardware (Milestone 3), also on Google Cloud:

```sh
deploy/tdx.sh builder    # creates the VM that builds the image, about $0.22 per hour
deploy/tdx.sh build      # builds the image, about 10 minutes the first time
deploy/tdx.sh boot       # starts a confidential VM from it, about $0.22 per hour
deploy/tdx.sh check      # chats with it, only if it runs exactly that image
deploy/tdx.sh tamper     # changes single bytes and confirms nothing works
deploy/tdx.sh down       # deletes everything; do this when finished
```

`image/build.sh` builds the same image on any x86-64 Linux machine with Docker.

## The idea in one minute

A normal inference provider says "we don't read your prompts". You have to believe it.

A confidential provider proves it:

1. The model server runs in a **confidential VM (CVM)**. The CPU encrypts the VM's memory, so the host machine and its administrators see only ciphertext.
2. When the VM boots, the CPU **measures** (hashes) what was loaded and signs a report with a key that chains to AMD or Intel.
3. The VM creates its own TLS key and puts that key's hash inside the signed report.
4. The client checks the signature, compares the measurement with the published release, and checks that the connection uses the attested key. If anything differs, it sends nothing.

Running a model is the well-solved part. Steps 2 to 4 are the product.

## How Tinfoil does it

Based on Tinfoil's public documentation, read on 30 December 2026.

| Piece | What it does | Our equivalent |
|---|---|---|
| CVM image (`cvmimage`) | Minimal read-only Ubuntu-based image, reproducible byte for byte, with no shell or package manager | Milestone 3 |
| Shim inside the CVM | Terminates TLS and serves the attestation document | `enclave/`, Milestone 1 |
| Attestation document | Signed hardware report, bound to the TLS key, the HPKE key and a client nonce | `attest/`, Milestone 1 |
| Modelwrap | Packs weights in a read-only volume. dm-verity checks every disk read against a pinned root hash | Milestone 3 |
| Sigstore log | Public, append-only record of the expected measurement for each release | Milestone 3 |
| GPU check | The CVM verifies the NVIDIA GPU at boot and refuses to start if that fails | Milestone 4 |
| Confidential model router | Runs in its own enclave, verifies each model enclave, then forwards requests | Milestone 5 |
| EHBP | Encrypts HTTP bodies to the enclave's key, so a proxy can read headers but not prompts | Milestone 5 |
| SDKs | OpenAI-style clients that verify before sending | Go in Milestone 1, Python in Milestone 5 |

For its GPU inference example, Tinfoil's documentation uses **vLLM**. The attestation and supply chain around the engine are what set it apart.

## Architecture

```text
 Your app
    |
    v
 Verifying client ---- 1. fetch attestation with a fresh nonce
    |                  2. check signature, measurement, key binding
    |                  3. only then send the prompt
    v
 Gateway (API keys, rate limits, usage)      <- Milestone 5
    |
    v
+---------------- Confidential VM ----------------+
|  Shim (Go): TLS key made here, attestation,     |
|             path allowlist, streaming proxy     |
|      |  localhost only                          |
|      v                                          |
|  Engine: llama.cpp -> vLLM, or our own engine   |
|      |                                          |
|      v                                          |
|  Weights: read-only, checked by dm-verity       |
+-------------------------------------------------+
    |
    v
 GPU in confidential-computing mode          <- Milestone 4
```

The engine sits behind a plain local HTTP interface. That lets us swap llama.cpp, vLLM and our own engine without touching the security code.

## Main decisions

**1. Build the attested path first, and our own engine alongside it.**
The original research puts confidential computing in month 4, after a custom runtime and server. That leaves the riskiest and most distinctive part until last. Here, the first milestone is a thin version of the whole product, using an existing engine.

| Approach | Gain | Cost |
|---|---|---|
| Own engine first | Deep understanding of inference | Months before anything resembles the product |
| **Attested path first (recommended)** | A working product shape early; engine stays swappable | The engine starts as someone else's code |
| Fork Tinfoil's components | Fastest demo | Less understanding, and licences must be checked first |

**2. Go for the shim, verifier and gateway. Python for the engine.**
Go gives small static binaries and good TLS control. It also has existing libraries for SEV-SNP (`go-sev-guest`), TDX (`go-tdx-guest`) and Sigstore (`sigstore-go`). We never write our own cryptography.

**3. Simulated hardware must never pass as real.**
A Mac cannot produce AMD or Intel reports, so local development uses a fake signer. The verifier rejects simulated reports unless the caller passes an explicit development flag.

**4. No Kubernetes, dashboard or billing until one attested model works on a real GPU.**

## What we protect against

| Threat | Defence | From |
|---|---|---|
| Someone reads traffic on the network | TLS that ends inside the CVM | M1 |
| A server impersonates the enclave | TLS key bound to the attestation report | M1 |
| An old report is replayed | Fresh client nonce in every report | M1 |
| Host administrator reads memory | CPU memory encryption | M2 |
| Code or weights are silently swapped | Measured image, dm-verity, public log | M3 |
| Data leaks on the way to the GPU | Attested GPU in confidential mode | M4 |

**Not covered, and we must say so publicly:** network metadata such as IP address and timing, side channels, denial of service, compromised client devices, and flaws in the AMD, Intel or NVIDIA hardware. Researchers with physical access have extracted SEV-SNP keys and forged TDX attestations ([tee.fail](https://tee.fail)).

## Roadmap

Each milestone ends with a test that passes or fails. We move on when it passes.

### Milestone 1: attested chat on the laptop, simulated hardware
**Build:** shim, verifier, command-line client, llama.cpp backend.
**Done when:** a streamed chat works through the verifier, and the client refuses to send if the key, measurement, nonce or signature is wrong.

### Milestone 2: real CPU enclave
**Build:** a real SEV-SNP signer and verifier, running on a Google Cloud N2D confidential VM.
**Done when:** the client on the laptop validates a report up to AMD's root certificate and rejects the same server on an ordinary VM.
**Limit to know about:** on a public cloud, the provider supplies the VM firmware, so the measurement does not cover our whole software stack. This milestone proves "genuine AMD hardware", not yet "exactly our code".

**Status:** done on 30 December 2026, on `n2d-standard-2` in us-central1-a. The client accepted the confidential VM and got a reply from our engine. It refused the same server on an ordinary VM, a wrong measurement, and a relay that passed on the genuine VM's report under its own TLS key.

How it works:
- The shim asks the processor for a report and attaches the certificate of the chip that signed it. The client holds AMD's root keys, so it checks the whole chain without contacting AMD.
- The client refuses a VM that the host may debug or migrate, and a host whose firmware is too old. "Too old" follows AMD's bulletins: level 31 on Milan and 30 on Genoa, which fix a flaw that let a malicious host forge measurements ([AMD-SB-3059](https://www.amd.com/en/resources/product-security/bulletin/amd-sb-3059.html), November 2026).
- The Google host we got ran level 31, exactly the minimum. Another host may be older; the client then refuses it and names the level it found. `MIN_FIRMWARE=<level> deploy/gcp.sh check` accepts that level for a test. Do not do that with real users' data.
- Google publishes the measurements of its VM firmware, so `check` compares against Google's list instead of trusting the VM's own word.
- The client does not check AMD's list of revoked certificates, and firmware levels say nothing about [AMD-SB-3061](https://www.amd.com/en/resources/product-security/bulletin/amd-sb-3061.html), for which AMD listed no level.

### Milestone 3: prove the code and the weights
**Build:** minimal read-only image, weights in a dm-verity volume, reproducible builds, measurements published to Sigstore.
**Done when:** changing one byte of the shim, config or weights makes the client refuse or the VM fail to start.
**Decision:** Intel TDX on Google Cloud (`c3-standard-4`). Google's AMD VMs measure only the firmware. TDX also measures the program the firmware starts, and that program is ours.

**Status:** the exit test passed on 30 December 2026, on real TDX machines. Publishing to Sigstore is prepared but not done.

| What we changed | One byte flipped on the finished disk | One byte changed, then rebuilt with new hashes |
|---|---|---|
| Nothing (control) | VM serves, client accepts | |
| Shim | VM never serves | VM serves, client refuses |
| Config | VM never serves | VM serves, client refuses |
| Weights | VM never serves | VM serves, client refuses |

"Config" is the model's configuration in the first column and the kernel's settings in the second.

How it works:
- The disk holds one boot program: a Linux kernel we compile, with every setting built in. Two of those settings are the root hashes of the system and the weights partitions. So the measurement of that one file covers the kernel, the shim, the engine, the configuration and the weights.
- The kernel checks every block it reads against those hashes and stops the machine if one differs. There is no shell, no login, no loadable driver and no console. If the engine or the shim stops, the VM turns itself off.
- `cmd/measure` works out the expected measurement from the image files, without running them. The VM's signed quote contained exactly the predicted value.
- The build uses fixed inputs (`image/sources.lock`, a dated Ubuntu archive) and runs without a network. Two separate machines produced the same 10 GB disk, byte for byte.
- The client checks the quote up to Intel's root certificate, then asks Intel for its list of patched hardware and revoked certificates. If Intel cannot be reached, the client refuses.

Limits to know about:
- **The virtual hardware is recorded, not derived.** The firmware measurement is one Google publishes. The value for the machine type (`rtmr0` in `deploy/platforms/`) was read from a genuine VM we started, because it includes tables that Google generates. We trust that first reading. If Google changes either one, the client refuses until we record and review a new file with `deploy/tdx.sh platform`.
- **Not published yet.** Until a release is in a public log, users must get the expected measurement from us directly. `.github/workflows/release-image.yml` builds twice, compares, and signs into Sigstore. It only runs when started by hand, because public entries can never be deleted. On GitHub's Free, Pro and Team plans it needs a public repository.
- The host can still turn the VM off or start an older release. The client only accepts the releases it was given.

### Milestone 4: confidential GPU
**Build:** vLLM on one confidential H100, with GPU attestation checked at boot.
**Done when:** the shim will not start the engine unless the GPU proves it is in confidential mode, and we have measured the speed cost against normal mode.

### Milestone 5: become a provider
**Build:** router, body encryption to the enclave, API keys, rate limits, token metering, Python SDK, PostgreSQL for accounts.
**Done when:** an outside developer can sign up, change a few lines of OpenAI client code, and get verified inference, while our gateway logs contain no prompt text.

### Milestone 6: run it as a business
Billing, dashboard, more models, failover, an external security audit, then compliance work such as SOC 2.

### Engine track, alongside the milestones
Our own inference engine, built to the same HTTP interface so it can replace llama.cpp at any time.

- **E1 (done):** load a small model's safetensors and write the transformer forward pass in PyTorch. *Done when its logits match the Hugging Face implementation within tolerance.* On Qwen2.5-0.5B the largest difference was 0.0002, on logits that reach 28.
- **E2 (done):** KV cache, sampling and streaming, served at `/v1/chat/completions`. *Done when the Milestone 1 client works with it unchanged.* Greedy replies match Hugging Face token for token on the five test prompts. On an M2 CPU it writes about 23 tokens per second, using about 2.4 GB of memory.
- **E3 (done):** continuous batching and KV memory management. *Done when concurrent throughput clearly beats one request at a time.* On an M2 CPU, 16 users together get 103 tokens per second, against 23 for one user at a time. Each of the 16 sees about 6 tokens per second. When cache memory runs out, the newest chats pause and resume later with the same reply.
- **E4:** GPU optimisation, quantization, and benchmarks against vLLM.

vLLM stays the production engine until ours wins on a workload we care about.

## Milestone 1 in detail

Everything runs on the laptop, with no cloud account and no GPU.

### Layout

```text
attest/          report format, verifier, AMD SEV-SNP, Intel TDX and simulated signers
enclave/         the shim that will run inside the CVM
client/          verifying HTTP transport
measure/         works out what a TDX VM will report from the image files
dhcp/            the small network client inside the image
image/           kernel options, pinned inputs and the reproducible build
cmd/shim/        shim binary
cmd/chat/        command-line client
cmd/measure/     prints the measurement clients should expect
cmd/init/        first process of the image: starts the engine and the shim
engine/          our own engine, `minillm` (engine track)
deploy/          scripts for the Milestone 2 and 3 cloud tests
```

### Build order

1. **Set up tools.** Install Go, Python 3.12 or newer, and llama.cpp. Run a small quantized model (about 0.5B to 1.5B parameters) with `llama-server` on localhost.
2. **Define the report.** One interface for getting a signed report, with a simulated implementation. The report carries 64 bytes of our data: a SHA-512 hash over a version label, the TLS public key hash and the client's nonce. SEV-SNP and TDX reports both have a 64-byte field for this, so the design carries over to real hardware.
3. **Write the verifier, tests first.** Check signature, then measurement, then nonce, then key binding. Start with the failure cases.
4. **Write the shim.** Generate the TLS key in memory. Serve `GET /.well-known/attestation?nonce=...`. Proxy only `/v1/chat/completions` and `/v1/models`. Never log bodies.
5. **Write the client.** Verify first, then pin the attested key on the connection that carries the prompt.
6. **Attack it.** Automated tests for a wrong key, wrong measurement, replayed nonce, forged signature, a simulated report without the development flag, a server swapped after verification, and redirects to another host. Each test also asserts that the server received no prompt.

### What it should feel like

```text
$ chat --measurement <expected> --allow-simulated "Hello"
WARNING  simulated attestation: no hardware protection
ok       signature, measurement, nonce, TLS key
Hello! How can I help?

$ chat --measurement <wrong> --allow-simulated "Hello"
REFUSED  measurement mismatch: server reports 3b28... Nothing was sent.
```

## Hardware and cost

The development machine is an Apple M2 with 8 GB of memory. That is enough for Milestone 1 and for E1 and E2 with small models. It is not enough for large models or anything using CUDA.

| Stage | Machine | Listed price, December 2026 |
|---|---|---|
| M1, E1, E2 | This laptop | Free |
| M2 | Google Cloud N2D with SEV-SNP | `n2d-standard-2` is about $0.085/hour in us-central1; SEV-SNP adds about $0.003 per vCPU-hour and a per-GB charge |
| M3 | Google Cloud `c3-standard-4` with TDX | About $0.22/hour in us-central1 |
| E3, E4 | Any ordinary rented NVIDIA GPU | Compare when needed |
| M4 | Azure NCC40ads H100 v5 (SEV-SNP) | $6.98/hour in East US 2; about $1.29/hour on spot (November) |
| M4 | VoltageGPU H100 VM (TDX) | $7.88/hour, billed per second |
| M4 | Phala H100 (TDX) | $3.08/hour, 24-hour minimum, Docker workloads only |

Most GPU figures come from a comparison published by VoltageGPU, which sells one of these options. Check each provider's own page before spending. Rent GPUs by the hour and shut them down after each session.

Azure and Phala put their own layer between the VM and the hardware report, so binding our TLS key works differently there. Compare this as well as price when choosing for Milestone 4.

## What changed from the original research

Most of it holds up: use vLLM rather than compete with it, offer an OpenAI-compatible API, use Go for infrastructure, delay Kubernetes. The changes are:

- **Order.** Attestation moves from month 4 to the first milestone.
- **Secure boot is not the key mechanism.** Secure boot restricts what may start. *Measured* boot records what did start, and that is what a remote client can verify.
- **Confidential GPUs can now be rented by the hour**, so they are a budgeting question rather than a distant goal.
- **The gateway must not see prompts.** An ordinary API gateway would break the privacy claim, so it needs either body encryption or its own enclave.
- **Dates became exit tests.** The six-month schedule had no evidence behind it.

## Open questions

1. Who is the first customer: developers wanting a private API, or companies in regulated fields? This decides the first production model and when compliance work starts.
2. What is the monthly budget for cloud and GPU time from Milestone 2 onwards?
3. When do we publish the first release to Sigstore, and does the repository become public for it?
4. What sets us apart from Tinfoil? Candidates are price, region, specific models, or our own engine.
5. What are the licences of the Tinfoil repositories? Check each one before copying any code. Reading them to learn is fine.

## Reading list

Read the first three before starting Milestone 1.

- [Tinfoil: backend infrastructure](https://docs.tinfoil.sh/verification/attestation-architecture.md)
- [Tinfoil: security and its limits](https://docs.tinfoil.sh/security.md)
- [Tinfoil: attestation document format](https://docs.tinfoil.sh/verification/predicate.md)
- [Tinfoil: Encrypted HTTP Body Protocol](https://docs.tinfoil.sh/resources/ehbp.md)
- [Tinfoil: CVM image and reproducible builds](https://docs.tinfoil.sh/verification/cvm-image.md)
- [Tinfoil: model weights](https://docs.tinfoil.sh/containers/models.md)
- [Google Cloud: Confidential VM pricing](https://cloud.google.com/confidential-computing/confidential-vm/pricing)
- [Confidential GPU provider comparison](https://voltagegpu.com/compare/confidential-gpu-clouds) (published by a vendor)
