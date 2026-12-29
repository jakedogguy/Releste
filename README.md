# Releste

Train a reinforcement learning agent to climb Celeste Classic (PICO-8), from 100 m to the summit.

![The viewer following a training run](.github/viewer.png)

The game runs on a native C engine ([ccleste](https://github.com/lemon32767/ccleste)). The agent learns with PPO and unlocks each new room once it clears the current one reliably.

## Install

Requires Linux or WSL2 with `gcc`, `git` and `curl`.

```bash
./scripts/setup_local.sh --backend cpu   # or rocm, cuda
source .venv/bin/activate
```

This installs the dependencies, downloads the game files and compiles the engine.

## Train

```bash
releste-train --config configs/smoke_test.yaml --run-name test    # quick check
releste-train --config configs/local_rocm.yaml --run-name climb   # full training
```

Add `--device cpu` to train without a GPU. On Radeon RX 6000 cards with ROCm, set `HSA_OVERRIDE_GFX_VERSION=10.3.0`. Checkpoints, CSVs, charts and replays are saved in `runs/<run-name>/`.

## Watch

In another terminal, while it trains:

```bash
releste-watch
```

Open http://localhost:8420 to see the climb live: the current room, the best attempts replayed, and where the agent gets stuck. The interface is in Spanish.

## Other commands

| Command | What it does |
|---|---|
| `releste-eval --model <zip> --level 0` | Test a checkpoint |
| `releste-plot runs/a runs/b` | Chart one run, or compare several |
| `releste-replay <file.replay.json> --out demo.gif` | Export an attempt as a GIF |
| `releste-info` | Show the detected hardware |

## Google Colab

Open [`notebooks/releste_colab.ipynb`](notebooks/releste_colab.ipynb) and run the cells in order.

## Credits

Celeste Classic was created by Maddy Thorson and Noel Berry. Its files are not included in this repository; the setup script downloads them.

Releste is MIT licensed. The bundled fonts, Shantell Sans and Alegreya Sans, use the SIL Open Font License.
