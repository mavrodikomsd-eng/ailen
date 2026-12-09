import gc
import tempfile
from pathlib import Path

import chess
import numpy as np
import torch

from encoding import (
    MAX_POLICY_TARGETS,
    SHARD_DTYPE,
    cp_to_wdl,
    encode_board_bitboards,
    move_to_policy_index,
    unpack_planes_batch,
)
from model import AilenNet
from train import ShardDataset, collate_batch, compute_loss, export_model_onnx


def test_encoding_and_policy_indices():
    b = chess.Board()
    # White pawn e2 -> bit 12 in plane 0
    bb = encode_board_bitboards(b)
    planes = unpack_planes_batch(bb[None, :], np.array([b.halfmove_clock], dtype=np.uint8))[0]
    assert planes.shape == (20, 8, 8)
    assert planes.reshape(20, 64)[0, 12] == 1.0
    assert planes.reshape(20, 64)[19, 0] == 1.0

    # After e2e4, Black pawn e7 -> flipped to square 12 in plane 0
    b.push_uci("e2e4")
    bb_black = encode_board_bitboards(b)
    planes_black = unpack_planes_batch(
        bb_black[None, :], np.array([b.halfmove_clock], dtype=np.uint8)
    )[0]
    assert planes_black.reshape(20, 64)[0, 12] == 1.0

    # Policy index uniqueness on startpos
    b0 = chess.Board()
    indices = {move_to_policy_index(b0, m) for m in b0.legal_moves}
    assert len(indices) == 20
    assert all(0 <= i < 4168 for i in indices)

    # Underpromotion slot check (>= 4096)
    bp = chess.Board("8/4P3/8/8/8/8/8/4K2k w - - 0 1")
    idx_n = move_to_policy_index(bp, chess.Move.from_uci("e7e8n"))
    idx_q = move_to_policy_index(bp, chess.Move.from_uci("e7e8q"))
    assert idx_n >= 4096
    assert idx_q < 4096


def test_training_step_on_tiny_shard():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        shard_path = tmp / "test_0000.bin"
        buf = np.zeros(64, dtype=SHARD_DTYPE)
        board = chess.Board()
        mv = chess.Move.from_uci("e2e4")
        idx = move_to_policy_index(board, mv)
        bb = encode_board_bitboards(board)
        wdl = np.array(cp_to_wdl(25.0), dtype=np.float32)

        for i in range(64):
            m_idx = np.zeros(MAX_POLICY_TARGETS, dtype=np.uint16)
            m_prob = np.zeros(MAX_POLICY_TARGETS, dtype=np.float32)
            m_idx[0] = idx
            m_prob[0] = 1.0
            buf[i] = (bb, 0, 1, 0, wdl, m_idx, m_prob)
        buf.tofile(shard_path)

        ds = ShardDataset([shard_path])
        batch = collate_batch([ds[i] for i in range(16)])
        model = AilenNet.from_preset("tiny")
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

        x, w, mi, mp = batch
        loss0, _, _ = compute_loss(model, x, w, mi, mp, 0.5)
        for _ in range(5):
            opt.zero_grad()
            loss, _, _ = compute_loss(model, x, w, mi, mp, 0.5)
            loss.backward()
            opt.step()
        loss_after, _, _ = compute_loss(model, x, w, mi, mp, 0.5)
        assert loss_after.item() < loss0.item(), f"{loss_after.item()} vs {loss0.item()}"

        onnx_out = tmp / "tiny_trained.onnx"
        export_model_onnx(model, onnx_out)
        assert onnx_out.exists() and onnx_out.stat().st_size > 100_000
        del ds
        gc.collect()


if __name__ == "__main__":
    test_encoding_and_policy_indices()
    test_training_step_on_tiny_shard()
    print("ALL PYTHON PARITY & TRAINING SMOKE TESTS PASSED")
