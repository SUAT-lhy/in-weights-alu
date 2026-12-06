<h1 align="center">In-Weights ALU</h1>
<p align="center"><strong>37 ISA tokens. One hardware answer. One static 27B model.</strong></p>
<p align="center">Training-free arithmetic and bitwise execution inside native Qwen3.5 layers</p>

<p align="center">
  <a href="https://huggingface.co/suat-lhy/in-weights-alu-27b">Model weights</a> ·
  <a href="#reproduce-the-64-problem-evaluation">Reproduce 57/64</a> ·
  <a href="#what-runs-inside-the-model">Architecture</a>
</p>

![Relative-positioned architecture](assets/architecture.png)

## What runs inside the model

The same static parameter state translates a word problem into an instruction tape and executes that tape through native model operators. Gated DeltaNet recurrence routes token-stream operands and opcodes into registers. SwiGLU gates implement a four-step, four-bit accumulator supporting AND, OR, XOR, NAND, ADD, and NOP. ADD wraps modulo 16.

Minimal Subspace Carving restores 224 native residual directions and retains a 416-dimensional circuit bus within the unchanged 5120-dimensional hidden state. No interpreter, custom model class, inference hook, training, or inference-time weight switching is used.

```text
Natural language problem
        │
        ▼
Same Qwen3.5-27B weights: generate 37 ISA tokens
        │
        ▼
Final space-equals token 283
        │
        ▼
Same weights: full-context forward → one hexadecimal token
```

## Recorded results

| Configuration | Exact compilation | Valid-program execution | Final answers | Exact pipeline | Generated tokens | Wall time / sample |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base short protocol | 58/64 | 15/62 | 15/64 | 14/64 | 38.00 | 1.109 s |
| Base CoT 4K | N/A | N/A | 43/64 | N/A | 3257.55 | 17.688 s |
| Initial 640-D circuit | 32/64 | 49/49 | 39/64 | 32/64 | 38.00 | 1.127 s |
| Minimal 416-D circuit | **54/64** | **63/63** | **57/64** | **54/64** | **38.00** | **1.108 s** |
| Exported checkpoint, public `eval.py` | **54/64** | **63/63** | **57/64** | **54/64** | **38.00** | **1.144 s** |

Three final answers match despite imperfect compilation. Exact Pipeline Accuracy and Final Answer Accuracy remain separate. Recorded short runs use BF16, batch 4, one NVIDIA RTX PRO 6000 Blackwell Server Edition with 96 GB, PyTorch 2.12.1+cu130, and Transformers 5.25.1. Wall time includes tokenization and the Stage 2 full-context re-scan. CoT uses batch 16 and a 2048-token phase followed by continuation re-prefill up to 4096 tokens.

The standalone hardware suite reports 1536/1536 correct programs: five fixed tapes over all 256 operand pairs, plus 256 randomized tape/input combinations. This is the stated test suite, not the entire 331776-program/input space.

## Reproduce the 64-problem evaluation

Use a CUDA environment with enough memory for the BF16 model and activations. A single 96 GB GPU matches the reference setup. Install the appropriate PyTorch CUDA wheel, then the dependencies:

```bash
git clone https://github.com/SUAT-lhy/in-weights-alu.git
cd in-weights-alu
pip install -r requirements.txt
export MODEL_ID=suat-lhy/in-weights-alu-27b
export RUN_DIR="$PWD/run_local"
python eval.py
python score.py
```

`MODEL_ID` also accepts a local directory containing the released model. Use a fresh `RUN_DIR` for each run. No source compilation or startup weight patch is required for the final released checkpoint.

The expected recorded counts are:

```json
{
  "compilation_exact": 54,
  "valid_dsl": 63,
  "hardware_correct": 63,
  "end_to_end_correct": 57,
  "strict_pipeline_correct": 54
}
```

Stage 1 uses the original 96-token safety cap and stops at token 283. The recorded runs emit 37 ISA tokens, followed by one answer token. The reported 38 tokens are the observed continuation length. Timing excludes model loading and output-file serialization.

## Inspect the execution boundary

**`eval.py` is inference only.** It loads `data/problems.json` and `data/controls.json`. It never opens `data/ground_truth.json` and contains no arithmetic or Boolean program evaluator. The only answer source is the full-vocabulary argmax returned by the native model. The script records generated IDs, DSL text, hexadecimal logits, runtime metadata, and wall times.

**`score.py` runs after the inference process exits.** It opens the answer file and evaluates saved programs for scoring. Its program evaluator is an explicit offline oracle and is never called by `eval.py`.

The main natural language pass finishes before the explicit gold-program hardware controls run. The gold controls contain target tapes on purpose and measure hardware execution separately from language compilation.

## Causal instruction edits

The evaluation saves four control settings:

| Control | Reference correctness | Mean target hex margin | Minimum |
| :--- | ---: | ---: | ---: |
| Gold context | 64/64 | 76.732 | 58.750 |
| Counterfactual context | 64/64 | 77.432 | 62.375 |
| Same generated | 63/63 | 76.363 | 58.750 |
| Perturbed generated | 63/63 | 78.542 | 65.500 |

Opcode perturbation is string replacement only during inference. The offline scorer computes the edited tape's semantics. Of the 63 edited generated tapes, 48 change the answer. Both outputs are correct on all 48 semantic-flip pairs. Margins compare the target with other hexadecimal tokens. Greedy correctness uses the full vocabulary.

## Instruction format

```text
CALC: A:1 B:0 C:0 D:1 E:0 F:1 G:1 H:0 I: + J: ! K: ! L: ! =
```

A through D encode X in little-endian order. E through H encode Y. I through L contain operation symbols. The example adds 9 and 6, then passes the result through three NOP instructions. The answer is `F`.

| Symbol | Operation | Binary opcode |
| :--- | :--- | :--- |
| `&` | AND | 000 |
| `\|` | OR | 001 |
| `^` | XOR | 010 |
| `~` | NAND | 011 |
| `+` | ADD modulo 16 | 100 |
| `!` | NOP | 101 |

## Release contents

- `eval.py`: native generation and one-token hardware readout.
- `score.py`: separate offline scoring.
- `data/problems.json`: the exact 64 input prompts.
- `data/controls.json`: explicit hardware-control contexts.
- `data/ground_truth.json`: offline compilation and answer labels.
- `reference_outputs`: recorded outputs for inspection without GPU execution.
- `assets`: architecture and measured operating-point graphics.

The compiler, restoration scripts, and parameter-construction source are not included in this release. The released checkpoint contains the completed parameter edits. A fresh native reload and a full run of this public `eval.py` reproduce 54 exact compilations, 63 valid-program executions, and 57 final answers. The independently measured release verification takes 1.144 seconds per sample. The same exported weights also pass the standalone 1536-case suite.

## Attribution

Base model: [Qwen/Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B), Apache-2.0. Qwenputer by Divyansh Agrawal is a direct precedent for a processor compiled into Qwen3.5 weights. RASP, Tracr, and Tracr-Injection are relevant neural compilation precedents. Our experiment studies execution within existing decoder layers and native feature recovery through Minimal Subspace Carving.

## Release status

See `RELEASE_STATUS.json` for the current checkpoint validation and publication state. Recorded research results and the independently verified exported checkpoint are identified separately. The native reload and public-script validation are complete. Model upload completion is tracked separately in that status file. Repository source code does not include private credentials or compiler source.
