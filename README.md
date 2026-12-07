# Reversi AI

I developed this project in March and April 2023, during my first year at the University of Toronto. I built and optimized a C search player, designed and trained a compact policy–value network using an adapted Python self-play framework, and embedded the trained value network in the C search engine.

## Project background

The work grew out of the Reversi labs and optional online leaderboard associated with APS105, Computer Fundamentals. The course used the same Part 2 submission for grading and leaderboard eligibility. I continued experimenting with search and learned evaluation beyond the lab deadline.

### Development timeline

These Windows Explorer screenshots show the preserved Python source files, TensorBoard event files, and model weights. The file modification dates support the March–April 2023 timeline. The two hostnames in the log screenshot are obscured. The historical GitHub commit and the training event records provide separate dated evidence. [April 2023 GitHub commit](https://github.com/AndrewOkiya/Reversi-based-RL/commit/19f6c8d760872e31df0c41c7d6d6467207fc408a) · [Extracted training summary](TRAINING_SUMMARY.md)

**Python source files**

![Windows Explorer showing the preserved Python files and their modification dates](docs/evidence/original-python-files.png)

**TensorBoard event files**

![Windows Explorer showing April 1, 2023 training log timestamps with the machine name obscured](docs/evidence/original-training-logs-redacted.png)

**Model weights**

![Windows Explorer showing the April 2023 modification dates of best.h5 and train.h5](docs/evidence/original-model-files.png)

## Repository structure

The files under [`Reversi/`](Reversi) are copied byte for byte from the saved 2023 project directory and retain their original relative paths. That directory contains the Python code I worked on in 2023, including the upstream code it builds on.

| From the 2023 archive | Role |
| --- | --- |
| `Reversi/src/__init__.py` | Original Python package marker |
| `Reversi/src/main.py`, `coach.py`, `referee.py`, and `test.py` in the same directory | Historical command-line entry point, training coordinator, match referee, and a manual checkpoint experiment |
| `Reversi/src/games/` | Game and player interfaces, board rules, compact network, and players |
| `Reversi/src/lib/` | MCTS and utility functions |
| [`Reversi/data/best.h5`](Reversi/data/best.h5) | Original self-play checkpoint used for the C deployment experiment |
| [`Reversi/LICENSE`](Reversi/LICENSE) | The upstream MIT license text as it appears in the 2023 project directory |

| Added for this repository | Role |
| --- | --- |
| `README.md` | Project history, source attribution, and the scope of the archive |
| [`TRAINING_SUMMARY.md`](TRAINING_SUMMARY.md) | Scalar loss summary extracted from the 2023 TensorBoard event files |
| `docs/evidence/` | Three Windows Explorer screenshots documenting the original file timestamps, with the machine name obscured in the log screenshot |
| `.gitignore` | Rules for ignoring local models, logs, build outputs, and editor files |
| `.gitattributes` | Preserves the original bytes and line endings of files in `Reversi/` when Git checks them out |

The original `Reversi/src/config.py` remains in the local archive because it contains machine-specific paths and a Botzone test endpoint. The Botzone entry point and packaging scripts, web demo, upstream tutorial and README, other checkpoints, raw logs, editor files, C sources, and APS105 course materials also remain in the local archive.

## Classical search-based player

The C player started with a one-move heuristic. In the search versions, I used Minimax with alpha–beta pruning and represented an 8×8 board with one 64-bit bitboard per color. One revision cached legal move masks by color and direction and updated them after each move. A subsequent revision replaced the recursive search with an explicit stack.

The handcrafted evaluation combines disc count, corner ownership, occupancy near empty corners, mobility, frontier discs, and position weights. The bitboard revisions retain an array-based fallback for other board sizes.

## Machine learning-based player

I adapted the game, search, and training framework from an existing Python Reversi project. I designed the compact network and extended the framework to carry position features through search and training.

The later model takes an 8×8 board and seven additional features covering corner occupancy, squares adjacent to empty corners, frontier discs, disc count, mobility, the player to move, and move number. A single-channel 3×3 convolution is added to the board representation after a ReLU activation. The result is flattened and concatenated with the features, then passed through a five-unit hidden layer. The model has 761 trainable parameters and two outputs, a 65-action policy including pass and a scalar position value.

## Training and deployment pipeline

1. **Generate experience.** The adapted Python player uses the network to guide Monte Carlo tree search. Self-play produces a policy target from visit counts and a value target from the game result. Rotations and reflections augment each position and its policy.
2. **Train and evaluate.** I trained the compact model on locally generated self-play data. The deployed checkpoint contains weights from my own training runs. TensorFlow/Keras fits the policy and value heads, and the training loop saves candidate weights and plays the candidate against the incumbent, swapping colors during the comparison. The configuration uses a 60% candidate win threshold on decisive games for promotion.
3. **Deploy the value network in C.** I embedded the learned convolution, shared dense layer, and value head as C arrays, then used the resulting score to evaluate leaves in the Minimax search. All 371 embedded parameters match the corresponding tensors in the surviving `best.h5` checkpoint to rounding precision. The C implementation uses an adapted forward pass and keeps the existing alpha–beta search.

## Dependencies and usage

The historical C player builds with a C compiler. Its original test harness used a course-supplied comparison library. The Python code uses NumPy and TensorFlow/Keras, writes HDF5 weight files, and records training events through TensorBoard. The 2023 profiler traces record GPU execution.

The original Python entry points live in `Reversi/src/main.py`. Running them requires the original local configuration, a matching HDF5 checkpoint for the RL player, and compatible NumPy and TensorFlow/Keras versions. The archive preserves the original NumPy aliases and an unfinished prediction-timing statement, both of which surfaced as errors in modern runtime checks. The 2023 source is provided for inspection as a historical snapshot. A separate local audit loaded the archived weights and rebuilt the C value-network player for a standard-opening check.

## Results and limitations

I completed the path from self-play and local neural network training to embedding learned weights in a C player. The [extracted training summary](TRAINING_SUMMARY.md) documents 74 epoch-level loss entries across 17 archived event files. Compute time and the available training data limited how far I could train and compare the models. In my recollection of the original experiments, the heuristic player remained stronger. A quantitative comparison would require a controlled match series.

## Third-party code and acknowledgments

The Python training and search framework was adapted from the Reversi project by im0qianqian. The upstream revision is `ef3723f`. Its MIT notice, including the Airyland copyright line, is preserved in `Reversi/LICENSE`. The board logic retains its attribution to Eric P. Nichols. [Python upstream at the archived revision](https://github.com/im0qianqian/Reversi-based-RL/tree/ef3723ffa26210bf04f19ffb72e5b9a43e54c448) · [Historical fork](https://github.com/AndrewOkiya/Reversi-based-RL)

The early C evaluator uses the same square-weight table and coefficients as Kartik Kukreja’s published Othello evaluator. The later bitboard versions retain that table and adjust the coefficients. The APS105 teaching staff supplied the lab interface and comparison players. I also used a language model to help understand existing code and troubleshoot the training environment. [Published Othello evaluator](https://github.com/kartikkukreja/blog-codes/blob/master/src/Heuristic%20Function%20for%20Reversi%20%28Othello%29.cpp)
