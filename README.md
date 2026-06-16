# Transformer-Based Sudoku Solver

## Overview

Sudoku solving is a structured reasoning task that requires understanding long-range dependencies and enforcing constraints across rows, columns, and 3×3 subgrids. While Transformer architectures excel at sequence modeling, a vanilla Transformer treats a Sudoku puzzle as a sequence of 81 tokens and does not explicitly capture the grid's underlying structure.

This project explores architectural modifications that make Transformers better suited for symbolic reasoning and constraint-satisfaction problems.

## Dataset

**Rohan Rao Sudoku Dataset** (~1M puzzle-solution pairs)

https://www.kaggle.com/datasets/rohanrao/sudoku

## Key Contributions

### Structure-Aware Positional Encoding

In a standard Transformer, each cell is assigned a 1D position (0–80). However, Sudoku is inherently a 2D problem where relationships are governed by rows, columns, and 3×3 blocks.

To address this mismatch, positional representations were redesigned to incorporate:

* Row index
* Column index
* Block index

This allows the model to explicitly capture Sudoku-specific structural relationships rather than relying solely on sequence position.

### BERT-Inspired Training Objective

Traditional autoregressive training predicts tokens using only previously observed tokens. While effective for language generation, Sudoku solving requires reasoning using information distributed throughout the entire grid.

To better align the learning objective with the task, a BERT-style masked prediction objective was adopted. Random cells were masked during training, and the model learned to recover their values using contextual information from surrounding cells, encouraging richer bidirectional reasoning.

### Iterative Transformer Blocks

To improve reasoning depth, iterative (looped) Transformer blocks were introduced. Rather than processing the puzzle only once, the same Transformer block was repeatedly applied, enabling progressive refinement of internal representations before prediction.

## Results

| Model                | Validation Accuracy |
| -------------------- | ------------------- |
| Vanilla Transformer  | 41.0%               |
| Modified Transformer | 86.5%               |

The proposed modifications improved validation accuracy from **41.0% to 86.5%**, representing a **111% relative improvement** over a vanilla Transformer baseline.

## Architecture Summary

```text
Sudoku Board
    │
    ▼
Enhanced Positional Encoding
    │
    ▼
Embedding Layer
    │
    ▼
Iterative Transformer Blocks
    │
    ▼
Masked Cell Prediction
    │
    ▼
Refined Sudoku Solution
```


## Technologies

* Python
* PyTorch
* NumPy
* Pandas
* Matplotlib


## Future Work

* Extend structure-aware positional representations to other structured reasoning tasks.
* Investigate Transformer-based approaches for classical planning domains such as Blocksworld, Sokoban, and Maze Navigation.
* Explore the integration of search and planning mechanisms with Transformer architectures.
* Develop neuro-symbolic approaches that combine learned representations with explicit constraints and planning operators.
* Study how similar architectural modifications can improve reasoning and planning performance in Large Language Models.
