"""RAM block server: loads transformer weights into memory, serves over TCP.

Run on the remote Mac to serve transformer blocks from RAM over Thunderbolt.
The local Mac fetches blocks on demand instead of streaming from SSD.

Usage:
    python3.11 ram_server.py --ckpt <path> [--lora <path>:<strength>] [--port 9999]
"""

import argparse
import io
import pickle
import socket
import struct
import sys
from pathlib import Path

import mlx.core as mx


def _parse_loras(raw: list[str]):
    loras = []
    for s in raw:
        if ":" in s and s.rsplit(":", 1)[-1].replace(".", "", 1).isdigit():
            p, sc = s.rsplit(":", 1)
            loras.append((str(Path(p).expanduser()), float(sc)))
        else:
            loras.append((str(Path(s).expanduser()), 1.0))
    return loras


BLOCK_PREFIX = "model.diffusion_model.transformer_blocks."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--port", type=int, default=9999)
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--max-gb", type=float, default=12.0,
                    help="Max GB of blocks to load (fits in RAM)")
    args = ap.parse_args()

    print(f"[ram] Loading checkpoint into RAM: {args.ckpt}", flush=True)
    weights = mx.load(args.ckpt)

    block_map: dict[int, dict[str, mx.array]] = {}
    resident: dict[str, mx.array] = {}

    for key, val in weights.items():
        if key.startswith(BLOCK_PREFIX):
            rest = key[len(BLOCK_PREFIX):]
            idx_str, _, param = rest.partition(".")
            try:
                idx = int(idx_str)
            except ValueError:
                resident[key] = val
                continue
            block_map.setdefault(idx, {})[param] = val
        else:
            resident[key] = val

    num_blocks = len(block_map)
    print(f"[ram] Found {num_blocks} blocks + {len(resident)} resident keys", flush=True)

    # Only load transformer blocks (skip resident — client has its own VAE etc.)
    max_bytes = int(args.max_gb * (1 << 30))
    del resident

    loaded_blocks = {}
    loaded_bytes = 0
    for idx in sorted(block_map.keys()):
        block_bytes = sum(v.nbytes for v in block_map[idx].values())
        if loaded_bytes + block_bytes > max_bytes:
            break
        mx.eval(list(block_map[idx].values()))
        loaded_blocks[idx] = block_map[idx]
        loaded_bytes += block_bytes
    block_map = loaded_blocks
    num_blocks = len(block_map)
    print(f"[ram] Loaded {num_blocks} blocks = {loaded_bytes / (1 << 30):.1f} GB", flush=True)

    def _serialize_block(idx):
        """Serialize block on demand (no pre-serialization, saves RAM)."""
        buf = io.BytesIO()
        d = {}
        for param, arr in block_map[idx].items():
            d[param] = {
                "data": bytes(arr),
                "shape": arr.shape,
                "dtype": str(arr.dtype),
            }
        pickle.dump(d, buf)
        return buf.getvalue()

    # TCP server
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 * 1024 * 1024)
    srv.bind((args.bind, args.port))
    srv.listen(2)
    print(f"[ram] Serving on {args.bind}:{args.port} ({num_blocks} blocks ready)", flush=True)

    while True:
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 * 1024 * 1024)
        print(f"[ram] Client {addr}", flush=True)
        try:
            while True:
                hdr = conn.recv(8)
                if not hdr or len(hdr) < 8:
                    break
                cmd, block_idx = struct.unpack("!II", hdr)
                if cmd == 0:  # GET_BLOCK
                    if block_idx in block_map:
                        data = _serialize_block(block_idx)
                        conn.sendall(struct.pack("!I", len(data)))
                        conn.sendall(data)
                    else:
                        conn.sendall(struct.pack("!I", 0))
                elif cmd == 1:  # GET_RESIDENT (not used)
                    conn.sendall(struct.pack("!I", 0))
                elif cmd == 2:  # GET_INFO
                    info = pickle.dumps({
                        "num_blocks": num_blocks,
                        "block_sizes": {i: sum(a.nbytes for a in block_map[i].values())
                                        for i in block_map},
                    })
                    conn.sendall(struct.pack("!I", len(info)))
                    conn.sendall(info)
                elif cmd == 255:  # CLOSE
                    break
        except (BrokenPipeError, ConnectionResetError):
            pass
        conn.close()
        print(f"[ram] Client {addr} disconnected", flush=True)


if __name__ == "__main__":
    main()
