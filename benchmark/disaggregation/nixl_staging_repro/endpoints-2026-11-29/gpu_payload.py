"""Three-GPU fixed-topology byte oracle for the staged NIXL transfer worker.

Real GPU gathers, NixlTransport WRITEs and status, wire encoding/decoding and
GPU scatters. Static reservations and local pipes stand in for bootstrap/ZMQ.
One completion observation is deliberately reported PENDING to exercise the
disjoint-source path regardless of link speed. This is a correctness check.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


ROOM = 53443
LAYERS, HEADS, DIM, PAGE = 4, 8, 64, 16
SRC_PAGES = np.array([7, 2, 8, 1, 5], dtype=np.int32)
DST_PAGES = np.array([4, 8, 2, 6, 1], dtype=np.int32)
POOL = 10 * PAGE
SHARD_BYTES = LAYERS * 2 * len(SRC_PAGES) * PAGE * (HEADS // 2) * DIM * 2
GUARD = 0xA5


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def tokens(pages, device):
    idx = torch.as_tensor(pages, device=device, dtype=torch.int64)
    return (idx[:, None] * PAGE + torch.arange(PAGE, device=device)).reshape(-1)


def pattern(row, head, plane, layer):
    # All values fit exactly into fp16. Plane, layer, physical token, head and dim vary.
    dim = torch.arange(DIM, device=row.device)
    return ((row[:, None, None] * 53 + head[None, :, None] * 97 + dim * 5
             + plane * 467 + layer * 211) % 2039).to(torch.float16)


def transport(gpu):
    from sglang.srt.disaggregation.nixl.transport import NixlTransport
    from sglang.srt.runtime_context import SpawnRanks, get_device, publish
    from sglang.srt.server_args import ServerArgs

    tp_size, world_rank = (1, 0) if gpu == 0 else (2, gpu - 1)
    publish(ServerArgs(model_path="dummy", device="cuda", tp_size=tp_size), role="test",
            ranks=SpawnRanks(world_rank=world_rank, gpu_id=gpu))
    check(get_device().device == "cuda" and get_device().gpu_id == gpu, "device context")
    torch.cuda.set_device(gpu)
    return NixlTransport.create(backend="UCX", backend_params={}, num_threads=0,
                                gpu_id=gpu, init_timeout_s=60)


def recv(pipe):
    if not pipe.poll(170):
        raise TimeoutError("waiting for GPU peer")
    msg = pipe.recv()
    if isinstance(msg, dict) and "error" in msg:
        raise RuntimeError(msg["error"])
    return msg


def agent_text(name):
    return name.decode("ascii") if isinstance(name, bytes) else name


def decoder(rank, pipe):
    from sglang.srt.disaggregation.common.staging_buffer import StagingBuffer, scatter_staging_to_kv
    from sglang.srt.disaggregation.nixl.conn import NixlKVManager, PEER_STAGING_KEY

    try:
        gpu = rank + 1
        net = transport(gpu)
        device = torch.device("cuda", gpu)
        offset = 256 * (rank + 1)
        dst = StagingBuffer(offset + SHARD_BYTES + 256, "cuda", gpu)
        dst.buffer.fill_(GUARD)
        net.register(PEER_STAGING_KEY, dst.get_ptr(), dst.get_size(), gpu)
        name = agent_text(net.agent_name)
        heads = torch.arange(rank * HEADS // 2, (rank + 1) * HEADS // 2, device=device)
        expected = [[pattern(tokens(SRC_PAGES, device), heads, plane, layer)
                     for layer in range(LAYERS)] for plane in range(2)]
        packed = torch.cat([x.flatten() for plane in expected for x in plane]).view(torch.uint8)
        torch.cuda.synchronize()
        pipe.send((name, net.agent_metadata, dst.get_ptr(), dst.get_size(), offset))
        src_name, src_meta = recv(pipe)
        net.import_registration(agent_name=src_name, metadata=src_meta, bases={}, devices={})
        pipe.send("armed")

        observed = []
        manager = NixlKVManager.__new__(NixlKVManager)
        manager.request_status = {ROOM: True}
        manager._staging_handler = SimpleNamespace(handle_chunk_arrived=lambda *args: observed.append(args))
        parts = recv(pipe)
        check(manager.handle_chunk_ready(parts), "control message was not CHUNK_READY")
        check(observed == [(ROOM, 0, 0, len(DST_PAGES), name)], f"wrong notice {observed}")
        raw = dst.buffer[offset:offset + SHARD_BYTES]
        check(torch.equal(raw, packed), f"wrong packed K/V for decode rank {rank}")
        check(bool((dst.buffer[:offset] == GUARD).all()) and
              bool((dst.buffer[offset + SHARD_BYTES:] == GUARD).all()), "destination staging guard overwritten")
        shape = (POOL, HEADS // 2, DIM)
        output = [[torch.full(shape, -1., device=device, dtype=torch.float16)
                   for _ in range(LAYERS)] for _ in range(2)]
        indices = torch.as_tensor(DST_PAGES, device=device, dtype=torch.int64)
        scatter_staging_to_kv(raw, *output, indices, PAGE, 1, 2, rank, HEADS, buffers_aligned_16=True)
        torch.cuda.synchronize()
        for plane in range(2):
            for layer in range(LAYERS):
                ref = torch.full_like(output[plane][layer], -1.)
                ref[tokens(DST_PAGES, device)] = expected[plane][layer]
                check(torch.equal(output[plane][layer], ref), f"wrong scattered KV or guard {rank, plane, layer}")
        pipe.send(dict(decode_rank=rank, gpu_device=gpu, destination_offset=offset, compared_bytes=SHARD_BYTES,
                       expected_and_actual_sha256=hashlib.sha256(packed.cpu().numpy().tobytes()).hexdigest(),
                       verified_layers=LAYERS, verified_planes=["K", "V"], ready_fields=[p.decode() for p in parts]))
        check(recv(pipe) == "close", "invalid close")
        net.close()
    except BaseException:
        pipe.send({"error": traceback.format_exc()})
        raise


class EndWorker(BaseException):
    pass


class SingleChunk:
    def __init__(self, chunk):
        self.chunk = chunk

    def get(self):
        if self.chunk is None:
            raise EndWorker
        chunk, self.chunk = self.chunk, None
        return chunk

    def put(self, chunk):
        raise AssertionError("unexpected requeue for ready reservations")


def sender(pipes):
    from sglang.srt.disaggregation.common.staging_buffer import StagingBuffer
    from sglang.srt.disaggregation.common.utils import TransferKVChunk
    from sglang.srt.disaggregation.nixl.conn import KVPoll, NixlKVManager, PEER_STAGING_KEY, STAGING_COPY_BUFFERS_ALIGNED_16_KEY
    from sglang.srt.disaggregation.transport.base import Result, Status

    net = transport(0)
    m = NixlKVManager.__new__(NixlKVManager)
    m.transport = net
    m._staging_keys = {}
    m._staging_registration_lock = threading.Lock()
    m.kv_args = SimpleNamespace(gpu_id=0, engine_rank=0, kv_data_ptrs=[1], total_kv_head_num=HEADS)
    m.attn_tp_size, m.attn_cp_size, m.pp_size = 1, 1, 1
    m.attn_tp_rank = m.attn_cp_rank = m.pp_rank = 0
    m.is_mla_backend = m.is_hybrid_mla_backend = m.enable_deferred_decode_kv_release = False
    m.kv_shard_state_peer_only = m.enable_kv_packing = False
    m.enable_staging = True
    m._staging_outstanding = {}
    m.request_status = {ROOM: KVPoll.WaitingForInput}
    m._peers, m.decode_kv_args_table, m.transfer_infos = {}, {}, {ROOM: {}}
    m.update_status = lambda room, status: m.request_status.__setitem__(room, status)
    m.note_send_finished = lambda room, record: None
    m.validate_aux_buffers = lambda *args: None

    def fail(*args, **kwargs):
        raise RuntimeError(f"worker failed {args} {kwargs}")
    m.conclude_failure = fail
    stage = StagingBuffer(2 * SHARD_BYTES + 256, "cuda", 0)
    stage.buffer.fill_(GUARD)
    root_key = m._register_staging_memory(stage.get_ptr(), stage.get_size())
    rows, heads = torch.arange(POOL, device="cuda"), torch.arange(HEADS, device="cuda")
    kv = [[pattern(rows, heads, p, l) for l in range(LAYERS)] for p in range(2)]
    m.kv_buffer_tensors = dict(k_buffers=kv[0], v_buffers=kv[1], page_size=PAGE)
    m.kv_buffer_tensors[STAGING_COPY_BUFFERS_ALIGNED_16_KEY] = True
    torch.cuda.synchronize()
    registrations = [recv(p) for p in pipes]
    offsets = {}
    for rank, (name, meta, ptr, size, offset) in enumerate(registrations):
        remote = net.import_registration(agent_name=name, metadata=meta, bases={PEER_STAGING_KEY: ptr},
                                         devices={PEER_STAGING_KEY: rank + 1})
        m._peers[name] = SimpleNamespace(remote=remote)
        m.decode_kv_args_table[name] = SimpleNamespace(agent_name=name, decode_tp_rank=rank, decode_tp_size=2,
            staging_base_ptr=ptr, staging_total_size=size, dst_kv_item_len=PAGE * (HEADS // 2) * DIM * 2,
            requires_dcp_relayout=False, dst_aux_ptrs=[], dst_aux_item_lens=[], unified_layout_error=None)
        m.transfer_infos[ROOM][name] = SimpleNamespace(room=ROOM, is_dummy=False, agent_name=name,
            dst_kv_indices=DST_PAGES.copy(), endpoint="127.0.0.1", dst_port=19001 + rank)
        offsets[name] = offset
        pipes[rank].send((agent_text(net.agent_name), net.agent_metadata))
    check(all(recv(p) == "armed" for p in pipes), "decode readiness")

    def reserved(req, page_start, num_pages, **kwargs):
        off = offsets[req.agent_name]
        return True, 0, off, 0, off + SHARD_BYTES
    m._try_create_staging_strategy = lambda buf: SimpleNamespace(staging_buffer=buf, check_ready=reserved)

    real_write, real_status = net.write_all, net.status
    posts, handles, wire, seen = {}, {}, [], []

    def observed_post(remote, copies):
        name = remote.agent_name
        check(name not in posts and len(copies) == 1, "expected one real WRITE per peer")
        copy = copies[0]
        check(copy.src == root_key and copy.dst == PEER_STAGING_KEY, "unexpected source/destination registration")
        check(copy.ranges.shape == (1, 3), "unexpected descriptor geometry")
        posts[name] = [int(x) for x in copy.ranges[0]]
        result = real_write(remote, copies)
        check(len(result) == 1, "expected one UCX handle")
        handles[name] = result[0]
        return result

    def qualified_status(handle):
        result = real_status(handle)
        if not seen and len(handles) == 1 and result.status is not Status.FAILED:
            seen.append(time.monotonic_ns())
            return Result(Status.PENDING)
        return result

    def forward(target, parts, **kwargs):
        rank = int(target.rsplit(":", 1)[-1]) - 19001
        name = registrations[rank][0]
        check(parts[0] == b"CHUNK_READY" and parts[5].decode() == name, "wrong routing")
        check(name in handles and real_status(handles[name]).status is Status.DONE, "early CHUNK_READY")
        check(name not in wire, "duplicate CHUNK_READY")
        wire.append(name)
        pipes[rank].send(parts)

    net.write_all, net.status = observed_post, qualified_status
    m._send_multipart_locked = forward
    chunk = TransferKVChunk(room=ROOM, prefill_kv_indices=SRC_PAGES.copy(), index_slice=slice(0, len(SRC_PAGES)),
                            is_last_chunk=False, prefill_aux_index=None, state_indices=None)
    try:
        m.transfer_worker(SingleChunk(chunk), stage)
    except EndWorker:
        pass
    names = [r[0] for r in registrations]
    check(seen and sorted(wire) == sorted(names), "expected one notification per peer after both writes")
    for rank, name in enumerate(names):
        check(posts[name] == [rank * SHARD_BYTES, offsets[name], SHARD_BYTES],
              f"wrong source registration offsets or lengths for rank {rank}: {posts[name]}")
    check(bool((stage.buffer[2 * SHARD_BYTES:] == GUARD).all()), "prefill staging guard overwritten")
    receipts = [recv(p) for p in pipes]
    check(receipts[0]["expected_and_actual_sha256"] != receipts[1]["expected_and_actual_sha256"],
          "peer payload patterns should be different")
    net.close()
    for p in pipes:
        p.send("close")
    return dict(verified=True, topology="one host, P1/D2, NIXL UCX, CUDA",
                source_offsets=[posts[n][0] for n in names], source_registration_count=1,
                first_completion_observation_gated=True, notifications_after_real_done=len(wire), peers=receipts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    check(torch.cuda.device_count() >= 3, "requires three visible GPUs")
    ctx = mp.get_context("spawn")
    channels = [ctx.Pipe() for _ in range(2)]
    children = [ctx.Process(target=decoder, args=(r, c[1])) for r, c in enumerate(channels)]
    for child in children:
        child.start()
    for _, child_pipe in channels:
        child_pipe.close()
    try:
        report = sender([c[0] for c in channels])
        for child in children:
            child.join(30)
            check(child.exitcode == 0, f"decoder exit {child.exitcode}")
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
                child.join()
        for parent_pipe, _ in channels:
            parent_pipe.close()


if __name__ == "__main__":
    main()
