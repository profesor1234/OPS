# OPS – Opstan GPU Miner

High-performance CUDA miner for the [Opstan](https://opstan.io) blockchain pool.

## Supported GPUs

| Generation | Architecture | Examples |
|---|---|---|
| GTX 10xx | sm_61 | GTX 1060, 1070, 1080 |
| RTX 20xx | sm_75 | RTX 2060, 2070, 2080 Ti |
| RTX 30xx | sm_86 | RTX 3070, 3080, 3090 |
| RTX 40xx | sm_89 | RTX 4070, 4080, 4090 |

## Performance (estimated)

| GPU | Hashrate |
|---|---|
| GTX 1060 6GB | ~220 MH/s |
| RTX 2080 Ti | ~700 MH/s |
| RTX 3080 | ~1.1 GH/s |
| RTX 3090 | ~1.4 GH/s |
| RTX 4090 | ~2.2 GH/s |

## Build (vast.ai / Linux)

Requires: `cuda:12.0.1-devel-ubuntu20.04` (or any CUDA 11.8+ devel image)

```bash
git clone https://github.com/profesor1234/OPS.git
cd OPS
make -j$(nproc)
```

## Run

```bash
./opstan_miner <pool_host> <pool_port> <your_account_address>

# Example:
./opstan_miner 188.137.225.141 4444 e64791b8beb922562611038e1edf1a11a4639ed059c7ca41f299dcc3aab983d5
```

### vast.ai one-liner (on-start script)

In the vast.ai instance **On-Start Script** field:

```bash
cd /root && git clone https://github.com/profesor1234/OPS.git && cd OPS && ACCOUNT=YOUR_ADDRESS bash start.sh
```

Or with environment variable:

```bash
export ACCOUNT=your_address_here
bash start.sh
```

## Windows (GTX 10xx local)

See `build.bat` — requires CUDA 11.8 + VS 2022 x64 Native Tools prompt.

```bat
build.bat
opstan_miner.exe 188.137.225.141 4444 YOUR_ADDRESS
```

## Key optimizations

- **Midstate precompute**: SHA-256 block 1 (bytes 0–63, constant per job) is hashed on the CPU once. Each GPU thread starts from the saved state — saves 1 of 6 SHA-256 compress calls (~16%)
- **Constant memory**: All fixed message blocks (3, 4, 5) and share target live in GPU `__constant__` cache
- **`__launch_bounds__(128, 8)`**: Compiler targets ≤32 registers/thread for maximum SM occupancy
- **Session-based nonce partitioning**: Upper 24 bits encode a session window — guarantees no nonce reuse across job changes, eliminating `duplicate_share` rejections
- **Multi-arch fat binary**: Single executable runs optimally on sm_61 through sm_89

## Protocol

Opstan pool wire protocol (JSON over TCP, newline-delimited):

```json
→ {"account":"<addr>","agent":"opstan-miner/0.4","op":"hello"}
← {"op":"welcome","session":"..."}
← {"op":"job","job":{"job_id":"...","version":536870912,"height":N,...}}
→ {"job_id":"...","nonce":12345678,"op":"submit"}
← {"op":"accepted","kind":"share","credit_diff1":5.32,...}
→ {"hashrate_hs":220000000,"op":"telemetry"}
```
