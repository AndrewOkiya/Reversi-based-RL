# Reversi AI

I developed this project in March and April 2023, during my first year at the University of Toronto. I built and optimized a C search player, designed and trained a compact policy–value network using an adapted Python self-play framework, and embedded the trained value network in the C search engine.

## Project background

The work grew out of the Reversi labs and optional online leaderboard associated with APS105, Computer Fundamentals. The course used the same Part 2 submission for grading and leaderboard eligibility. I continued experimenting with search and learned evaluation beyond the lab deadline.

## Repository structure

This repository presents a technical retrospective in `README.md`. The historical source snapshots, training artifacts, and course materials are part of the local project archive.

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

The archive lacks a complete dependency list for the original Python environment. A later local check loaded the archived weights on CPU with TensorFlow 2.16 and legacy Keras. Temporary compatibility changes were needed to run a short self-play, training, and model evaluation cycle. The C value-network player was also rebuilt and checked on the standard opening. Reproducing these checks requires the archived implementations and checkpoints.

## Results and limitations

I completed the path from self-play and local neural network training to embedding learned weights in a C player. The archived logs document several short training runs. Compute time and the available training data limited how far I could train and compare the models. In my recollection of the original experiments, the heuristic player remained stronger. The surviving training traces and checkpoints establish that the pipeline ran. A quantitative comparison would require a controlled match series.

## Third-party code and acknowledgments

The Python training and search framework was adapted from the Reversi project by im0qianqian. Its board logic credits Eric P. Nichols. The early C evaluator uses the same square-weight table and coefficients as Kartik Kukreja’s published Othello evaluator. The later bitboard versions retain that table and adjust the coefficients. The APS105 teaching staff supplied the lab interface and comparison players. I also used a language model to help understand existing code and troubleshoot the training environment. [Python upstream](https://github.com/im0qianqian/Reversi-based-RL) · [Published Othello evaluator](https://github.com/kartikkukreja/blog-codes/blob/master/src/Heuristic%20Function%20for%20Reversi%20%28Othello%29.cpp)
