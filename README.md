# AgenticBench: Comprehensive Testing Framework

A unified testing framework for evaluating performance and energy consumption of modern agentic AI systems.

## Features

- **Energy Profiling**: Integration with Perun for hardware-agnostic energy measurement
- **Multi-Framework Support**: AutoGen and LangChain adapters
- **Benchmark Suite**: HotpotQA, MATH, HumanEval, and more
- **Statistical Analysis**: Performance-energy trade-off analysis
- **Visualization**: Publication-quality plots and reports

## Project Structure

```
AgenticBench/
├── core/                    # Core framework logic
├── frameworks/              # Agent framework adapters
├── benchmarks/              # Benchmark suite modules
├── utils/                   # Utility functions
├── analysis/                # Post-processing tools
├── tests/                   # Unit + integration tests
├── data/                    # Benchmark datasets
├── configs/                 # Configuration files
├── results/                 # Experiment results
└── scripts/                 # Execution scripts
```

## Quick Start

See SETUP.md for detailed setup instructions.

## Usage

```bash
python scripts/run_experiments.py \
    --config configs/example_config.yaml \
    --benchmark hotpotqa \
    --framework autogen \
    --data-path ./data
```

## License

MIT License

## Citation

If you use AgenticBench in your research, please cite:

```
@misc{agenticbench2026,
  title={AgenticBench: Comprehensive Testing Framework for Agentic AI Systems},
  author={Barker, Logan},
  year={2026}
}
```
