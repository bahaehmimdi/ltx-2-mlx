"""Remote block server: runs transformer blocks 24-47 over TCP.

Usage on remote Mac:
    cd ~/ltx-2-mlx
    /Library/Frameworks/Python.framework/Versions/3.11/bin/python3 \
        scripts/remote_blocks.py \
        --lora models/ltx-2.5-mlx-bf16-distilled/ltx25_turbo_distill_r256.safetensors
"""
import sys, argparse, gc, struct, socket, functools
sys.path.insert(0, "packages/ltx-core-mlx/src")
sys.path.insert(0, "packages/ltx-pipelines-mlx/src")
print = functools.partial(print, flush=True)

import mlx.core as mx
import numpy as np
from pathlib import Path

# --- TCP helpers ---

def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(n - len(buf), 65536))
        if not chunk:
            raise ConnectionError("connection closed")
        buf.extend(chunk)
    return bytes(buf)

def recv_array(sock):
    header = recv_exact(sock, 16)
    ndim, dtype_len = struct.unpack("!QQ", header)
    dtype_str = recv_exact(sock, dtype_len).decode()
    shape_data = recv_exact(sock, ndim * 8)
    shape = struct.unpack(f"!{ndim}Q", shape_data)
    nbytes = struct.unpack("!Q", recv_exact(sock, 8))[0]
    data = recv_exact(sock, nbytes)
    return mx.array(np.frombuffer(data, dtype=np.dtype(dtype_str)).reshape(shape))

def recv_maybe_array(sock):
    flag = struct.unpack("!B", recv_exact(sock, 1))[0]
    if flag == 0:
        return None
    return recv_array(sock)

def send_array(sock, arr):
    arr_np = np.array(arr)
    dtype_str = str(arr_np.dtype).encode()
    header = struct.pack("!QQ", len(arr_np.shape), len(dtype_str))
    sock.sendall(header)
    sock.sendall(dtype_str)
    shape_data = struct.pack(f"!{len(arr_np.shape)}Q", *arr_np.shape)
    sock.sendall(shape_data)
    data = arr_np.tobytes()
    sock.sendall(struct.pack("!Q", len(data)))
    sock.sendall(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="models/ltx-2.5-mlx-bf16-distilled")
    parser.add_argument("--lora", default=None)
    parser.add_argument("--start", type=int, default=24)
    parser.add_argument("--end", type=int, default=47)
    parser.add_argument("--port", type=int, default=9876)
    args = parser.parse_args()

    MODEL_DIR = Path(args.model_dir)

    from ltx_core_mlx.model.transformer.model import LTXModel, LTXModelConfig
    from ltx_core_mlx.loader.block_streaming import BlockStreamer, BlockLoraSource
    from ltx_core_mlx.loader.sd_ops import LTXV_LORA_COMFY_RENAMING_MAP, LTXV_LORA_BLOCK_PREFIX
    import json

    with open(MODEL_DIR / "embedded_config.json") as f:
        cfg_raw = json.load(f)
    config = LTXModelConfig.from_checkpoint_config(cfg_raw["transformer"])

    dit = LTXModel(config)
    dit.transformer_blocks = dit.transformer_blocks[:1]
    shared_block = dit.transformer_blocks[0]

    streamer = BlockStreamer(
        MODEL_DIR / "transformer-distilled.safetensors",
        "transformer.transformer_blocks.",
    )
    print(f"BlockStreamer ready: {streamer.block_count} blocks, serving {args.start}-{args.end}")

    lora_sources = None
    if args.lora:
        lora_source = BlockLoraSource(
            lora_path=args.lora,
            block_prefix=LTXV_LORA_BLOCK_PREFIX,
            strength=1.0,
            sd_ops=LTXV_LORA_COMFY_RENAMING_MAP,
        )
        lora_sources = [lora_source]
        n = sum(1 for i in range(args.start, args.end + 1) if lora_source.has_block(i))
        print(f"LoRA: {n}/{args.end - args.start + 1} blocks with deltas")

    mx.set_cache_limit(0)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", args.port))
    srv.listen(1)
    print(f"Listening on port {args.port}...")

    while True:
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"Connection from {addr}")
        try:
            while True:
                cmd = recv_exact(conn, 1)
                if cmd == b'\x00':
                    video_hidden = recv_array(conn)
                    audio_hidden = recv_array(conn)
                    video_adaln_params = recv_array(conn)
                    audio_adaln_params = recv_array(conn)
                    video_prompt_adaln_params = recv_array(conn)
                    audio_prompt_adaln_params = recv_array(conn)
                    av_ca_video_params = recv_array(conn)
                    av_ca_audio_params = recv_array(conn)
                    av_ca_a2v_gate_params = recv_array(conn)
                    av_ca_v2a_gate_params = recv_array(conn)
                    video_text_embeds = recv_maybe_array(conn)
                    audio_text_embeds = recv_maybe_array(conn)
                    video_rope_freqs = recv_maybe_array(conn)
                    audio_rope_freqs = recv_maybe_array(conn)
                    video_cross_rope_freqs = recv_maybe_array(conn)
                    audio_cross_rope_freqs = recv_maybe_array(conn)
                    video_attention_mask = recv_maybe_array(conn)
                    audio_attention_mask = recv_maybe_array(conn)

                    mx.eval(video_hidden, audio_hidden)

                    import time
                    t0 = time.time()
                    for i in range(args.start, args.end + 1):
                        prev = i - 1 if i > args.start else None
                        streamer.bind(shared_block, i, evict_previous=prev,
                                      lora_sources=lora_sources)
                        video_hidden, audio_hidden = shared_block(
                            video_hidden=video_hidden,
                            audio_hidden=audio_hidden,
                            video_adaln_params=video_adaln_params,
                            audio_adaln_params=audio_adaln_params,
                            video_prompt_adaln_params=video_prompt_adaln_params,
                            audio_prompt_adaln_params=audio_prompt_adaln_params,
                            av_ca_video_params=av_ca_video_params,
                            av_ca_audio_params=av_ca_audio_params,
                            av_ca_a2v_gate_params=av_ca_a2v_gate_params,
                            av_ca_v2a_gate_params=av_ca_v2a_gate_params,
                            video_text_embeds=video_text_embeds,
                            audio_text_embeds=audio_text_embeds,
                            video_rope_freqs=video_rope_freqs,
                            audio_rope_freqs=audio_rope_freqs,
                            video_cross_rope_freqs=video_cross_rope_freqs,
                            audio_cross_rope_freqs=audio_cross_rope_freqs,
                            video_attention_mask=video_attention_mask,
                            audio_attention_mask=audio_attention_mask,
                            block_idx=i,
                        )
                        mx.eval(video_hidden, audio_hidden)
                        gc.collect(); mx.clear_cache()

                    dt = time.time() - t0
                    print(f"  Blocks {args.start}-{args.end}: {dt:.1f}s")

                    send_array(conn, video_hidden)
                    send_array(conn, audio_hidden)
                    del video_hidden, audio_hidden
                    gc.collect(); mx.clear_cache()

                elif cmd == b'\xff':
                    print("Quit command received")
                    break
        except (ConnectionError, struct.error) as e:
            print(f"Connection closed: {e}")
        finally:
            conn.close()

if __name__ == "__main__":
    main()
