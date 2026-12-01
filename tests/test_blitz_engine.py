"""End-to-end verification suite for BlitzEngine modular architecture."""

from __future__ import annotations

from pathlib import Path

import chess
import numpy as np
import torch

from checkpoint_manager import (
    BaseCheckpointManager,
    HuggingFaceCheckpointManager,
    LocalCheckpointManager,
    align_optimizer_and_grads,
)
from distill import compute_distillation_loss, fen_to_tensors, main as distill_main
from features import (
    CLASSIC_19_FEATURES,
    DEFAULT_FEATURES,
    BoardFeature,
    CastlingRightsFeature,
    FeatureContext,
    FeaturePipeline,
    FeatureSchema,
    GamePhase,
    LichessDivider,
    Plane8x8,
    bitboard_to_plane,
    fen_to_input,
    pgn_to_inputs,
    register_feature,
)
from infer import BlitzInferenceEngine
from lczero import (
    LIGHTWEIGHT_LC0_TEACHER_URL,
    NUM_POLICY_MOVES,
    POLICY_INDEX,
    lc0_index_to_move,
    legal_move_mask,
    load_lc0_teacher,
    move_to_lc0_index,
)
from model import BlitzEngine, BlitzEngineConfig, supports_native_bf16
from train import detect_hardware_profile, main as train_main


SAMPLE_PGN = """
[Event "Immortal Test"]
[Site "Lichess"]
[White "PlayerA"]
[Black "PlayerB"]
[Result "1-0"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 7. Bb3 d6
8. c3 O-O 9. h3 Nb8 10. d4 Nbd7 11. Nbd2 Bb7 12. Bc2 Re8 13. Nf1 Bf8
14. Ng3 g6 15. Bg5 h6 16. Bd2 Bg7 1-0
"""


def test_lichess_divider_phases_and_bounds() -> None:
    start_board = chess.Board()
    assert LichessDivider.majors_and_minors(start_board) == 14
    assert not LichessDivider.backrank_sparse(start_board)
    assert LichessDivider.mixedness(start_board) == 0
    assert LichessDivider.classify_board(start_board) == GamePhase.OPENING

    end_board = chess.Board("4k3/8/4K3/4P3/8/8/7r/3R4 w - - 0 40")
    assert LichessDivider.majors_and_minors(end_board) == 2
    assert LichessDivider.classify_board(end_board) == GamePhase.ENDGAME

    x_pgn = pgn_to_inputs(SAMPLE_PGN)
    assert x_pgn.ndim == 4
    assert x_pgn.shape[1:] == (25, 8, 8)
    assert x_pgn.shape[0] == 32


def test_color_canonical_symmetry_and_features() -> None:
    w_fen = "rnbqk1nr/ppp2ppp/3p4/4p3/1bB1P3/2NP1Q2/PPP2PPP/R1B1K1NR w KQkq - 1 5"
    b_fen = chess.Board(w_fen).mirror().fen()

    pipe = FeaturePipeline(DEFAULT_FEATURES)
    w_t = fen_to_input(w_fen, pipe)
    b_t = fen_to_input(b_fen, pipe)

    # Without `is_black`, ALL 25 default channels are 100% color-symmetric!
    for ch_idx, ch_name in enumerate(pipe.channel_manifest):
        assert torch.allclose(w_t[ch_idx], b_t[ch_idx]), f"Asymmetry in channel {ch_name}"

    us_pin_idx = pipe.channel_manifest.index("feat:PinnedPiecesFeature:us")
    assert w_t[us_pin_idx, 2, 2].item() == 1.0

    us_chk_idx = pipe.channel_manifest.index("feat:PossibleChecksFeature:us_targets")
    assert w_t[us_chk_idx, 6, 5].item() == 1.0


def test_pydantic_feature_schema_validation_and_custom_registration() -> None:
    # Verify automatic class-prefixed channel naming and strict Pydantic validation
    cr = CastlingRightsFeature()
    assert cr.num_channels == 4
    assert cr.channel_names == [
        "feat:CastlingRightsFeature:us_kingside",
        "feat:CastlingRightsFeature:us_queenside",
        "feat:CastlingRightsFeature:them_kingside",
        "feat:CastlingRightsFeature:them_queenside",
    ]
    validated = cr.extract_validated(chess.Board())
    assert validated.to_array().shape == (4, 8, 8)
    assert float(validated.us_kingside.sum()) == 64.0

    class CenterOccupationSchema(FeatureSchema):
        center_squares: Plane8x8

    @register_feature
    class CenterControlFeature(BoardFeature[CenterOccupationSchema]):
        name = "test_center_occupation"
        schema = CenterOccupationSchema

        def extract(
            self,
            board: chess.Board,
            planes: CenterOccupationSchema,
            ctx: FeatureContext | None = None,
        ) -> None:
            center_bb = chess.BB_D4 | chess.BB_E4 | chess.BB_D5 | chess.BB_E5
            bitboard_to_plane(
                board.occupied_co[board.turn] & center_bb,
                board.turn,
                planes.center_squares,
            )

    pipe = FeaturePipeline([*CLASSIC_19_FEATURES, "test_center_occupation"])
    assert pipe.num_channels == 20
    assert pipe.channel_manifest[-1] == "feat:CenterControlFeature:center_squares"
    t = fen_to_input("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1", pipe)
    assert t.shape == (20, 8, 8)
    assert t[19, 3, 4].item() == 1.0


def test_lc0_1858_move_bijection_white_and_black() -> None:
    assert len(POLICY_INDEX) == NUM_POLICY_MOVES == 1858

    tricky_fens = [
        chess.STARTING_FEN,
        "r3k2r/pP1pqpb1/bn2pnp1/2pPN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq c6 0 1",
        "r3k2r/pppbbppp/2n2q1P/1P2p3/2Ppn3/BN2PNP1/Pp1PQPB1/R3K2R b KQkq c3 0 1",
    ]
    for fen in tricky_fens:
        board = chess.Board(fen)
        seen_indices: set[int] = set()
        for mv in board.legal_moves:
            idx = move_to_lc0_index(mv, board.turn)
            assert 0 <= idx < 1858
            assert idx not in seen_indices, f"Collision on move {mv} in {fen}"
            seen_indices.add(idx)
            recovered = lc0_index_to_move(idx, board)
            assert recovered == mv

        mask = legal_move_mask(board)
        assert int(mask.sum().item()) == board.legal_moves.count()


def test_dory_weight_surgery_zero_init_invariant() -> None:
    torch.manual_seed(123)
    cfg_19 = BlitzEngineConfig(feature_names=list(CLASSIC_19_FEATURES), channels=64)
    model_19 = BlitzEngine(cfg_19).eval()

    cfg_25 = BlitzEngineConfig(feature_names=list(DEFAULT_FEATURES), channels=64)
    model_25 = BlitzEngine(cfg_25).eval()

    compiled_sd = {f"_orig_mod.{k}": v.clone() for k, v in model_19.state_dict().items()}
    report = model_25.load_compatible_state_dict(
        compiled_sd, old_channel_manifest=cfg_19.channel_manifest
    )
    assert report["performed_surgery"] is True
    assert report["preserved_channels"] == 18
    assert len(report["new_zero_init_channels"]) == 7  # type: ignore[arg-type]

    fen = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
    x19 = fen_to_input(fen, model_19.pipeline).unsqueeze(0)
    x25 = fen_to_input(fen, model_25.pipeline).unsqueeze(0)

    with torch.no_grad():
        for loops in (1, 2, 3, 4):
            p19, v19 = model_19(x19, num_loops=loops)
            p25, v25 = model_25(x25, num_loops=loops)
            assert torch.allclose(p19, p25, atol=1e-5)
            assert torch.allclose(v19, v25, atol=1e-5)


def test_checkpoint_manager_hierarchy_and_standalone_train(tmp_path: Path) -> None:
    assert issubclass(HuggingFaceCheckpointManager, BaseCheckpointManager)
    assert issubclass(LocalCheckpointManager, BaseCheckpointManager)

    ckpt_dir = tmp_path / "sup_ckpts"
    pgn_file = tmp_path / "games.pgn"
    pgn_file.write_text(SAMPLE_PGN, encoding="utf-8")

    # Standalone supervised training (`train.py`) with zero teacher/distill coupling
    train_main(
        [
            "--checkpoint-dir",
            str(ckpt_dir),
            "--data-path",
            str(pgn_file),
            "--channels",
            "64",
            "--effective-batch-size",
            "8",
            "--micro-batch-size",
            "4",
            "--num-workers",
            "0",
            "--save-every-steps",
            "1",
            "--log-every",
            "1",
            "--max-steps",
            "2",
            "--no-compile",
        ]
    )
    assert (ckpt_dir / "latest.pt").exists()
    assert (ckpt_dir / "model.safetensors").exists()

    mgr = LocalCheckpointManager(local_dir=ckpt_dir)
    dummy = BlitzEngine(BlitzEngineConfig(channels=64))
    resumed = mgr.auto_resume(dummy)
    assert resumed.resumed is True
    assert resumed.global_step == 2

    # Verify resilience if checkpoint directory is deleted mid-run before saving
    import shutil

    shutil.rmtree(ckpt_dir)
    opt = torch.optim.AdamW(dummy.parameters(), lr=1e-3)
    mgr.save_checkpoint(
        model=dummy,
        optimizer=opt,
        scheduler=None,
        scaler=None,
        global_step=3,
        samples_seen=24,
        dataset_offset=24,
    )
    mgr.close()
    assert (ckpt_dir / "latest.pt").exists()
    assert (ckpt_dir / "step_000003.pt").exists()


def test_native_bf16_detection_t4_vs_ampere(monkeypatch) -> None:
    class _FakeProps:
        def __init__(self, major: int, minor: int, name: str, total_memory: int) -> None:
            self.major = major
            self.minor = minor
            self.name = name
            self.total_memory = total_memory

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda _idx: None)
    monkeypatch.setattr(torch.version, "hip", None)

    # Tesla T4 (sm_75): must fall back to float16 + GradScaler even if emulated bf16 reports True
    cur_major = [7]
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: _FakeProps(
            cur_major[0],
            5 if cur_major[0] == 7 else 0,
            "Tesla T4" if cur_major[0] == 7 else "NVIDIA A100-SXM4-40GB",
            (15 if cur_major[0] == 7 else 40) * 1024**3,
        ),
    )
    monkeypatch.setattr(
        torch.cuda,
        "is_bf16_supported",
        lambda including_emulation=True: True if including_emulation else (cur_major[0] >= 8),
    )
    assert supports_native_bf16(0) is False
    t4_hw = detect_hardware_profile()
    assert t4_hw.amp_dtype == torch.float16
    assert t4_hw.use_scaler is True
    assert t4_hw.micro_batch_size == 512

    # NVIDIA L4 / A100 (sm_80+): must select native bfloat16 without GradScaler
    cur_major[0] = 8
    assert supports_native_bf16(0) is True
    a100_hw = detect_hardware_profile()
    assert a100_hw.amp_dtype == torch.bfloat16
    assert a100_hw.use_scaler is False
    assert a100_hw.micro_batch_size == 2048


def test_distillation_loss_masks_illegal_moves_nan_free() -> None:
    board = chess.Board()
    mask = legal_move_mask(board).unsqueeze(0)
    s_pol = torch.zeros((1, NUM_POLICY_MOVES), requires_grad=True)
    t_pol = torch.randn((1, NUM_POLICY_MOVES)) * 3.0
    s_wdl = torch.zeros((1, 3), requires_grad=True)
    t_wdl = torch.tensor([[1.0, 2.0, 0.5]])

    loss, pol_l, val_l = compute_distillation_loss(
        s_pol, s_wdl, t_pol, t_wdl, legal_mask=mask, temperature=2.0, wdl_alpha=0.5
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(pol_l) and torch.isfinite(val_l)
    assert s_pol.grad is not None
    assert torch.isfinite(s_pol.grad).all()
    # Illegal moves must receive zero gradient so 100% capacity goes to legal moves
    assert torch.all(s_pol.grad[0][~mask[0]] == 0.0)
    assert torch.any(s_pol.grad[0][mask[0]] != 0.0)


def test_real_lc0_teacher_and_end_to_end_distill_resume_and_infer(tmp_path: Path) -> None:
    weights_dir = tmp_path / "weights"
    ckpt_dir = tmp_path / "ckpts"

    teacher = load_lc0_teacher(
        LIGHTWEIGHT_LC0_TEACHER_URL, device="cpu", cache_dir=weights_dir
    )
    _, lc0_t = fen_to_tensors(chess.STARTING_FEN)
    with torch.no_grad():
        t_pol, t_wdl = teacher(lc0_t.unsqueeze(0))
    assert t_pol.shape == (1, 1858)
    assert t_wdl.shape == (1, 3)

    board = chess.Board()
    masked = t_pol[0].masked_fill(~legal_move_mask(board), float("-inf"))
    best_move = lc0_index_to_move(int(masked.argmax().item()), board)
    assert best_move.uci() in {"e2e4", "d2d4", "g1f3", "c2c4"}

    pgn_file = tmp_path / "sample.pgn"
    pgn_file.write_text(SAMPLE_PGN, encoding="utf-8")

    common_args = [
        "--lc0-weights",
        LIGHTWEIGHT_LC0_TEACHER_URL,
        "--weights-dir",
        str(weights_dir),
        "--checkpoint-dir",
        str(ckpt_dir),
        "--data-path",
        str(pgn_file),
        "--channels",
        "64",
        "--effective-batch-size",
        "8",
        "--micro-batch-size",
        "4",
        "--num-workers",
        "0",
        "--save-every-steps",
        "1",
        "--log-every",
        "1",
        "--no-compile",
    ]
    distill_main([*common_args, "--max-steps", "3"])

    assert (ckpt_dir / "latest.pt").exists()
    assert (ckpt_dir / "model.safetensors").exists()
    assert (ckpt_dir / "config.json").exists()
    assert sorted(p.name for p in ckpt_dir.glob("step_*.pt")) == [
        "step_000002.pt",
        "step_000003.pt",
    ]

    # Auto-resume from step 3 -> step 5
    distill_main([*common_args, "--max-steps", "5"])
    assert sorted(p.name for p in ckpt_dir.glob("step_*.pt")) == [
        "step_000004.pt",
        "step_000005.pt",
    ]

    mgr = HuggingFaceCheckpointManager(local_dir=ckpt_dir)
    dummy = BlitzEngine(BlitzEngineConfig(channels=64))
    resumed = mgr.auto_resume(dummy)
    mgr.close()
    assert resumed.resumed is True
    assert resumed.global_step == 5
    assert resumed.samples_seen == 5 * 8

    for ckpt_file in (ckpt_dir / "model.safetensors", ckpt_dir / "latest.pt"):
        engine, _ = BlitzInferenceEngine.from_pretrained(
            checkpoint_path=str(ckpt_file), device="cpu"
        )
        pred = engine.predict_fen(chess.STARTING_FEN, loops=2, top_k=3)
        assert chess.Move.from_uci(pred.best_move_uci) in chess.Board().legal_moves
        assert len(pred.top_moves) == 3
        assert abs(sum(pred.wdl) - 1.0) < 1e-4

        bench = engine.benchmark_latency(loops=1, warmup=2, iterations=5)
        assert bench["mean_ms"] > 0.0


def test_channels_last_fused_adam_resume_surgery_and_grad_alignment(tmp_path: Path) -> None:
    if torch.cuda.is_available():
        accel_dev = torch.device("cuda")
        use_fused = True
    elif torch.backends.mps.is_available():
        accel_dev = torch.device("mps")
        use_fused = True
    else:
        accel_dev = torch.device("cpu")
        use_fused = False

    # 1) Save checkpoint from 26-channel (`DEFAULT_FEATURES` + `is_black`) `channels_last` model
    m1 = BlitzEngine(
        BlitzEngineConfig(feature_names=[*DEFAULT_FEATURES, "is_black"], channels=64)
    ).to(device=accel_dev, memory_format=torch.channels_last)
    opt1 = torch.optim.AdamW(m1.parameters(), lr=1e-3, fused=use_fused)
    x1 = torch.randn(2, m1.in_channels, 8, 8, device=accel_dev).to(
        memory_format=torch.channels_last
    )
    p1, v1 = m1(x1, num_loops=1)
    (p1.sum() + v1.sum()).backward()
    align_optimizer_and_grads(opt1)
    opt1.step()

    mgr1 = LocalCheckpointManager(local_dir=tmp_path)
    mgr1.save_checkpoint(
        model=m1,
        optimizer=opt1,
        scheduler=None,
        scaler=None,
        global_step=1,
        samples_seen=2,
        dataset_offset=2,
    )
    mgr1.close()

    # 2) Resume into 25-channel (`DEFAULT_FEATURES`) `channels_last` model with Weight Surgery + fused AdamW
    m2 = BlitzEngine(BlitzEngineConfig(feature_names=list(DEFAULT_FEATURES), channels=64)).to(
        device=accel_dev, memory_format=torch.channels_last
    )
    opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-3, fused=use_fused)
    mgr2 = LocalCheckpointManager(local_dir=tmp_path)
    resumed = mgr2.auto_resume(model=m2, optimizer=opt2, device=accel_dev)
    mgr2.close()
    assert resumed.resumed is True
    assert resumed.surgery_report.get("performed_surgery") is True

    x2 = torch.randn(2, m2.in_channels, 8, 8, device=accel_dev).to(
        memory_format=torch.channels_last
    )
    p2, v2 = m2(x2, num_loops=2)
    (p2.sum() + v2.sum()).backward()

    # Simulate `torch.compile` backward allocating contiguous gradients for `channels_last` conv weights
    m2.input_block.stem_conv.weight.grad = torch.randn(
        m2.input_block.stem_conv.weight.shape, device=accel_dev
    ).contiguous()
    m2.output_block.policy_conv.weight.grad = torch.empty_strided(
        m2.output_block.policy_conv.weight.shape,
        (32 * 64 // 32, 1, 1, 1),
        device=accel_dev,
    ).normal_()

    align_optimizer_and_grads(opt2)
    opt2.step()

    for p in m2.parameters():
        assert p.grad is not None
        assert p.stride() == p.grad.stride()
        assert opt2.state[p]["exp_avg"].stride() == p.stride()
        assert opt2.state[p]["exp_avg_sq"].stride() == p.stride()

    # 3) Cross-hardware resume: accelerator `fused=True` checkpoint -> CPU `fused=False` optimizer
    m_cpu = BlitzEngine(BlitzEngineConfig(feature_names=list(DEFAULT_FEATURES), channels=64))
    opt_cpu = torch.optim.AdamW(m_cpu.parameters(), lr=1e-3, fused=False)
    mgr_cpu = LocalCheckpointManager(local_dir=tmp_path)
    mgr_cpu.auto_resume(model=m_cpu, optimizer=opt_cpu, device="cpu")
    mgr_cpu.close()
    assert not opt_cpu.param_groups[0].get("fused", False)
    p_cpu, v_cpu = m_cpu(torch.randn(2, m_cpu.in_channels, 8, 8), num_loops=1)
    (p_cpu.sum() + v_cpu.sum()).backward()
    align_optimizer_and_grads(opt_cpu)
    opt_cpu.step()
