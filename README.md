# Releste

Train a reinforcement learning agent to climb Celeste Classic (PICO-8), from 100 m to the summit.

![The viewer following a training run](.github/viewer.png)

The game runs on a native C engine ([ccleste](https://github.com/lemon32767/ccleste)). The agent learns with PPO and unlocks each new room once it clears the current one reliably.

## Install

Runs on WSL2 (Ubuntu 24.04), on the CPU. You need `gcc`, `git` and `curl`.

```bash
./scripts/setup.sh
source .venv/bin/activate
```

This installs the dependencies, downloads the game files and compiles the engine.

## Train

```bash
releste-train --config configs/smoke_test.yaml --run-name test   # quick check
releste-train --config configs/wsl_cpu.yaml --run-name climb     # full training
```

Checkpoints, CSVs, charts and replays are saved in `runs/<run-name>/`.

To continue a run where it left off, with the same rooms unlocked:

```bash
releste-train --config configs/wsl_cpu.yaml --run-name climb --resume runs/climb/checkpoints/latest.zip
```

`--timesteps` sets how many steps to train; when resuming, they are added to the ones already done.

## Watch

In another terminal, while it trains:

```bash
releste-watch
```

Open http://localhost:8420 to follow the climb live:

- **Rooms:** 30 bars, one per room. Pink means cleared. Click or drag to pick one.
- **Room:** the best attempts replayed, the height of the last 40, and the clears left to unlock the next room.
- **History:** every attempt by height, clear rate or reward. Point at one to read it.

## Other commands

| Command | What it does |
|---|---|
| `releste-eval --model <zip> --level 0` | Test a checkpoint |
| `releste-plot runs/a runs/b` | Chart one run, or compare several |
| `releste-replay <file.replay.json> --out demo.gif` | Export an attempt as a GIF |
| `releste-info` | Show the CPU and library versions |

## Credits

Celeste Classic was created by Maddy Thorson and Noel Berry. Its files are not included in this repository; the setup script downloads them.

Releste is MIT licensed.
