# BlitzEngine (`ZeroLoop`)

Motor neural de xadrez de **latência ultra-baixa (`< 2ms` em GPU, zero busca MCTS/Alpha-Beta)** inspirado na arquitetura **NVIDIA Dory (Latent-Recurrent / Looped Architecture)**, com sistema **Plug-and-Play de Features** (incluindo o divisor de fases oficial `Divider.scala` do Lichess), **motor de treino desacoplado (`train.py`)**, **destilação *on-the-fly* (`distill.py`)** a partir de redes oficiais `.pb.gz` do **Leela Chess Zero (`lczero/`)** e **checkpointing extensível (`checkpoint_manager/`)**.

100% portátil e resiliente entre **Google Colab (A100 / L4)** e **Kaggle (T4 x2)** com retomada automática (*Auto-Resume*) e upload assíncrono em segundo plano via **Hugging Face Hub**.

---

## Estrutura Modular do Projeto

```text
blitz-engine/
├── features/                  # Features Plug-and-Play (1 arquivo por feature, auto-descoberta)
│   ├── __init__.py            # FeaturePipeline, fen_to_input, pgn_to_inputs
│   ├── base.py                # BoardFeature, FeatureContext, @register_feature, base 12 canais
│   ├── divider.py             # Port exato do Divider.scala oficial do Lichess
│   ├── castling_rights.py     # Direitos de roque (4 canais)
│   ├── en_passant.py          # Casa alvo de en passant (1 canal)
│   ├── is_black.py            # Cor original do jogador da vez (1 canal)
│   ├── edge_plane.py          # Plano de borda preenchido com 1s (1 canal)
│   ├── game_phase.py          # Opening / Middlegame / Endgame via LichessDivider (3 canais)
│   ├── pinned_pieces.py       # Peças cravadas nossas e do oponente (2 canais)
│   └── possible_checks.py     # Casas possíveis de xeque nosso e do oponente (2 canais)
│
├── lczero/                    # Integração dedicada ao Leela Chess Zero (isolada do core)
│   ├── __init__.py
│   ├── policy_map.py          # Tabela oficial dos 1.858 lances + máscara legal
│   ├── encoder.py             # Codificador canônico de 112 planos (FEN único e histórico PGN)
│   ├── pb_reader.py           # Parser protobuf nativo de arquivos .pb.gz (zero dependências extras)
│   └── teacher.py             # Lc0TeacherNet em PyTorch puro (SE-ResNet + Smolgen Transformer)
│
├── checkpoint_manager/        # Persistência desacoplada por classe abstrata
│   ├── __init__.py
│   ├── base.py                # BaseCheckpointManager (ABC) + LocalCheckpointManager
│   └── huggingface.py         # HuggingFaceCheckpointManager (HF Hub auto-resume + upload async)
│
├── model.py                   # Arquitetura BlitzEngine estilo Dory + Weight Surgery automático
├── train.py                   # Engine genérica de treino (DDP, AMP, torch.compile) + SupervisedChessObjective
├── distill.py                 # Objetivo de Knowledge Distillation Lc0 conectado ao Trainer de train.py
└── infer.py                   # Motor de inferência rápida (< 2ms), máscara legal e benchmark CUDA
```

---

## Como Rodar (Colab A100/L4 ou Kaggle T4 x2)

Gerenciado com [`uv`](https://docs.astral.sh/uv/) (`pyproject.toml` + `uv.lock`):

```bash
uv sync

export HF_TOKEN="hf_seu_token_aqui"
export HF_REPO_ID="seu-usuario/blitz-engine-checkpoints"

# 1. Knowledge Distillation a partir de uma rede oficial Lc0 (recomendado):
# Detecta A100/L4 (bf16) vs T4 (fp16+GradScaler) e sobe DDP automaticamente no T4 x2!
uv run python distill.py

# 2. Ou treino supervisionado standalone (sem Lc0 Teacher) direto de PGNs ou dataset HF:
uv run python train.py --data-path ./partidas.pgn
```

Também compatível com `torchrun`:
```bash
uv run torchrun --nproc_per_node=2 distill.py
```

---

## Inferência e Benchmark de Latência (`< 2ms`)

```bash
# Baixa automaticamente `model.safetensors` (ou `latest.pt`) de $HF_REPO_ID e mede latência para loops=1..4:
uv run python infer.py \
  --fen "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3" \
  --loops 2 \
  --benchmark-all-loops
```

Para testar o benchmark da arquitetura localmente sem checkpoint treinado:
```bash
uv run python infer.py --untrained --compile --benchmark-all-loops
```

---

## Adicionando Novas Features *Plug-and-Play* (com Pydantic)

Basta criar um novo arquivo em `features/` (ex.: `features/hanging_pieces.py`) definindo o schema Pydantic dos canais. `num_channels` e os nomes `feat:{NomeDaClasse}:{campo}` são gerados automaticamente pela classe base `BoardFeature`:

```python
import chess
from features.base import (
    BoardFeature,
    FeatureContext,
    FeatureSchema,
    Plane8x8,
    bitboard_to_plane,
    register_feature,
)


class HangingPiecesSchema(FeatureSchema):
    us: Plane8x8
    them: Plane8x8


@register_feature
class HangingPiecesFeature(BoardFeature[HangingPiecesSchema]):
    name = "hanging_pieces"
    schema = HangingPiecesSchema

    def extract(
        self,
        board: chess.Board,
        planes: HangingPiecesSchema,
        ctx: FeatureContext | None = None,
    ) -> None:
        us = board.turn
        for color, target_plane in ((us, planes.us), (not us, planes.them)):
            enemy = not color
            hanging_bb = 0
            for sq in chess.scan_reversed(board.occupied_co[color] & ~board.kings):
                if board.is_attacked_by(enemy, sq) and not board.is_attacked_by(color, sq):
                    hanging_bb |= chess.BB_SQUARES[sq]
            if hanging_bb:
                bitboard_to_plane(hanging_bb, us, target_plane)
```

O pacote `features/` descobre o arquivo automaticamente ao importar! Depois passe `--features "castling_rights,...,hanging_pieces"` no `distill.py` ou `train.py` — e o **Weight Surgery** preserva os pesos dos canais antigos e inicializa os novos canais com zero.
