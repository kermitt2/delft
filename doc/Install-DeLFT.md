# DeLFT Installation

Get the GitHub repo:

```sh
git clone https://github.com/kermitt2/delft
cd delft
```
It is advised to first set up a virtual environment to avoid falling into one of these gloomy python dependency marshlands:

```sh
uv venv --python 3.11
source .venv/bin/activate
uv pip install pip 
```

Install the project in editable state:

```sh
# macOS or Linux CPU (torch is included automatically;
# on macOS arm64 the wheel ships with MPS / Apple Silicon GPU support)
uv pip install -e .

# Linux with CUDA 12.8 — modern GPUs (Turing sm_75 and above: RTX 20/30/40 series, A100, H100, L40S, …)
uv pip install -e ".[gpu]" --extra-index-url https://download.pytorch.org/whl/cu128

# Linux with CUDA 12.6 — pre-Turing GPUs (V100 sm_70, P100 sm_60). See "Older NVIDIA GPUs" below.
uv pip install -e ".[gpu-pre-turing]" --extra-index-url https://download.pytorch.org/whl/cu126
```

> **Note:** Pick exactly one of `[gpu]` or `[gpu-pre-turing]` — they pin different PyTorch CUDA wheels (cu128 vs cu126) and cannot coexist. The base install (no extra) pulls the standard PyTorch wheel from PyPI — a CPU build on Linux, and a native build on macOS arm64 that includes MPS (Apple Silicon GPU) support automatically.

> **For training a model:** add the `[dev]` extras (which include `wandb`, `pytest`, `ruff`) — e.g. `uv pip install -e ".[gpu,dev]"`. The base install does not include `wandb`, so training with W&B tracking (`--wandb`) requires the dev extras (or `pip install wandb` ad-hoc). Inference-only setups don't need this.

DeLFT 1.x is built on PyTorch and is tested with Python 3.10 to 3.13. It will exploit your available GPU with the condition that a compatible CUDA 12.8 driver is installed. The exact patch version on PyPI may be ahead of this page; check the PyPI badge in the [README](https://github.com/kermitt2/delft#readme) for the current release.

For the PyTorch / CUDA compatibility matrix, see the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

### Older NVIDIA GPUs (V100 and other pre-Turing cards)

Pre-Turing GPUs hit two distinct issues with modern PyTorch wheels.

**Issue 1 — cuDNN 9 dropped sm < 7.5.** PyTorch 2.4+ bundles cuDNN 9, which dropped support for compute capabilities below sm_75 — V100 (sm_70), P100 (sm_60), and other pre-Turing GPUs. On those devices, the first cuDNN-backed RNN op (e.g. `nn.LSTM` inside the `BidLSTM_*` architectures) raises `RuntimeError: cuDNN version ... is not compatible with devices with SM < 7.5`.

DeLFT detects this at device-pick time and disables cuDNN automatically. RNN training falls back to PyTorch's native (non-fused) kernels — functional but slower (typically 3–5× on LSTM-heavy workloads). Transformer architectures (`BERT_*`, `BERT_CRF`, etc.) are unaffected since they don't go through cuDNN's RNN path. You'll see a one-line message at startup when the fallback kicks in:

```
cuDNN disabled: Tesla V100-SXM2-32GB (sm_70) is below the cuDNN 9 floor (sm_75); ...
```

**Issue 2 — CUDA 12.8+ wheels dropped sm_70 kernels entirely.** The `[gpu]` extra installs `torch==2.11.0+cu128`, whose binary kernels target sm_75 and above. On a V100, the first generic CUDA op (e.g. `nn.Embedding` lookup — *not* a cuDNN op, so the cuDNN fallback above does not help) crashes with:

```
torch.AcceleratorError: CUDA error: no kernel image is available for execution on the device
```

DeLFT detects this at device-pick time and aborts immediately with an actionable error rather than letting the job die mid-training. To diagnose your wheel:

```sh
python -c "import torch; print(torch.__version__, torch.cuda.get_arch_list())"
```

If `sm_70` is missing from the arch list, install the dedicated extra which pins a torch wheel that still ships sm_70 kernels:

```sh
uv pip install -e ".[gpu-pre-turing]" --extra-index-url https://download.pytorch.org/whl/cu126
```

If your cluster's GPU pool is heterogeneous (e.g. mixing V100 with RTX3090/A6000/L40S), the cuDNN auto-disable runs per-job — but the wheel-side issue is global to the venv. Either keep a separate `gpu-pre-turing` venv for the V100 nodes, or use the `gpu-pre-turing` extra for all nodes (modern GPUs run fine on the cu126 wheel, just slightly older toolkit).

## Upgrading

DeLFT's public API — the `Sequence` and `Classifier` wrappers, the application CLIs, the data formats, and the architecture names — has stayed stable across releases. Most upgrade work is therefore about the runtime environment and saved artifacts rather than your own code.

### From 0.3.x to 0.4.x

The 0.4.x line modernized the (then TensorFlow-based) stack:

- **Python 3.10 or 3.11 required** (3.8 and 3.9 are no longer supported).
- **TensorFlow 2.17 / `tf_keras` 2.17** replaced the older TensorFlow setup.
- **LMDB embedding caches** moved from the legacy pickle format to raw `float32` bytes (directly readable from other languages, used by [GROBID](https://github.com/kermitt2/grobid)). Convert existing caches once, or simply rebuild them:
  ```sh
  python -m delft.utilities.convert_lmdb_embeddings --input <old-lmdb-path> --output <new-lmdb-path>
  ```
- **ELMo support was removed** — use transformer models or static embeddings instead.

0.4.x is the last TensorFlow-based release line. If you are still on 0.3.x today, you can upgrade straight to 1.x (PyTorch): apply the LMDB note above, then follow the next section.

### From 0.4.x to 1.x (migration to PyTorch)

The 1.x lines replace the TensorFlow/Keras backend with **PyTorch**. The public API, CLI entrypoints, architecture names and data formats are unchanged, but the runtime and the saved weights are not.

What changed under the hood:

| Area | 0.4.x (TensorFlow) | 1.x (PyTorch) |
|------|--------------------|-----------------|
| DL backend | `tensorflow` 2.17 / `tf_keras` 2.17 | `torch` 2.11 |
| Transformers | `transformers` 4.x, wrapped as Keras layers | `transformers` 5, native PyTorch |
| CRF layer | `tensorflow-addons` CRF + custom ChainCRF | [`pytorch-crf`](https://pypi.org/project/pytorch-crf/) + custom ChainCRF (`crf_pytorch.py`) |
| GPU / CUDA | CUDA 12.1 | CUDA 12.8 (`torch==…+cu128`) |
| ELMo | supported (`--use-ELMo`) | removed |
| Models of 0.4.x | — | read from their Keras weights (`delft[tensorflow-models]`), or converted |
| New | — | ModernBERT, ONNX export, W&B resume, SLURM / `torchrun` |

Upgrade steps:

1. **Reinstall into a fresh virtual environment** — this avoids leftover `tensorflow` / `tf_keras` / `tensorflow-addons` packages conflicting with the new stack:
   ```sh
   uv venv --python 3.11
   source .venv/bin/activate
   uv pip install pip
   uv pip install -e ".[gpu]" --extra-index-url https://download.pytorch.org/whl/cu128   # Linux GPU
   # or: uv pip install -e .   # macOS / CPU
   ```
2. **Keep your models of 0.4.x, or convert them.** DeLFT 1.x reads a model trained with TensorFlow as it is: its `config.json`, its `preprocessor.json` and its Keras weights (`model_weights.hdf5`, with the configuration and the tokenizer of its transformer when it has one). Reading HDF5 needs `h5py`, which comes with an extra:
   ```sh
   pip install "delft[tensorflow-models]"
   ```
   `Sequence.load` and `Classifier.load` then load such a model from its directory, from an archive or from the Hugging Face Hub, as any other, and it labels as it did with 0.4.x. To write its weights as safetensors once, after which it loads without `h5py`:
   ```sh
   python -m delft.utilities.convert_tensorflow_model \
       --input data/models/sequenceLabelling/grobid-date-BidLSTM_CRF_FEATURES \
       --output converted/grobid-date-BidLSTM_CRF_FEATURES
   ```
   Without `--output` the safetensors are written next to the Keras weights, which are kept: DeLFT 1.x then reads the former, DeLFT 0.4.x the latter. Neither the embeddings nor the transformer of the model are needed for the conversion.

   What to know:
    - Every architecture is read, sequence labelling and text classification, with or without transformer, but `BERT_CRF_CHAR` and `BERT_CRF_CHAR_FEATURES`, which 1.x does not have, `dpcnn`, whose Keras model did not use its convolutions, and the models reading ELMo embeddings. These are to be trained again, and loading one says so.
    - The scores are those of TensorFlow (within 1e-5), and so are the labels. Where 0.4.x did not mask the padding (`BidLSTM_CNN`, `BidLSTM_CNN_CRF`, and the decoding of `BERT_CRF` and `BERT_CRF_FEATURES`), a text got other labels next to a longer one than alone in its batch: 1.x gives it the latter, whatever the batch.
    - A `bert` text classifier of 0.4.x keeps its head (the pooled output of the transformer, a softmax over the classes), which its configuration records as `tensorflow_head` when it is saved again.
    - The model needs the embeddings it was trained with, under the same name in the registry.

   The GROBID models (under `data/models` and on the Hugging Face Hub) have been regenerated for PyTorch and work out of the box. The other models of 0.4.x (NER, dataset mentions, text classifiers) are no longer shipped: take them from a 0.4.x checkout, or train them again.
3. **Replace ELMo usages.** The `--use-ELMo` flag and the `use_ELMo` parameter are gone; use a transformer architecture (`BERT_CRF`, `BERT_ChainCRF`, …) with a domain-specific model (SciBERT, BioBERT, CamemBERT, …), or static embeddings (GloVe, fastText).
4. **LMDB caches** built before 0.4.x: convert (or rebuild) them as in the previous section. Caches already in the 0.4.x `float32` format are reused as-is.

> If you imported DeLFT internals directly (rather than the `Sequence` / `Classifier` wrappers), note that the TensorFlow modules have been removed. The PyTorch equivalents are `delft/utilities/crf_pytorch.py`, `delft/sequenceLabelling/models.py`, and `delft/sequenceLabelling/data_loader.py`. The DataLoader worker policy shared by both task families lives in `delft/utilities/dataloader_utils.py`.

## Loading resources locally

Required resources to train models (static embeddings, pre-trained transformer models) will be downloaded automatically, in particular via Hugging Face Hub using the model name identifier. However, if you wish to load these resources locally, you need to notify their local path in the resource registry file. 

Edit the file `delft/resources-registry.json` and modify the value for `path` according to the path where you have saved the corresponding embeddings. The embedding files must be unzipped. For instance, for loading glove-840B embeddings from a local path:

```json
{
    "embeddings": [
        {
            "name": "glove-840B",
            "path": "/PATH/TO/THE/UNZIPPED/EMBEDDINGS/FILE/glove.840B.300d.txt",
            "type": "glove",
            "format": "vec",
            "lang": "en",
            "item": "word"
        },
        ...
    ],
    ...
}

```

For pre-trained transformer models (for example downloaded from Hugging Face), you can indicate simply the path to the model directory, as follow:


```json
{
    "transformers": [
        {
            "name": "scilons/scilons-bert-v0.1",
            "model_dir": "/media/lopez/T52/models/scilons/scilons-bert-v0.1/",
            "lang": "en"
        },
        ...
    ],
    ...
}
```

For older transformer formats with just config, vocab and checkpoint weights file, you can indicate the resources like this:

```json
{
    "transformers": [
        {
            "name": "dmis-lab/biobert-base-cased-v1.2",
            "path-config": "/media/lopez/T5/embeddings/biobert_v1.2_pubmed/bert_config.json",
            "path-weights": "/media/lopez/T5/embeddings/biobert_v1.2_pubmed/model.ckpt-1000000",
            "path-vocab": "/media/lopez/T5/embeddings/biobert_v1.2_pubmed/vocab.txt",
            "lang": "en"
        },
        ...
    ],
    ...
}
```

## Logging training runs to Weights & Biases

DeLFT can stream training metrics to [Weights & Biases](https://wandb.ai). To enable it:

1. Create a `.env` file at the root of the project containing your credentials:

    ```
    WANDB_API_KEY=your_api_key
    WANDB_PROJECT=your_project_name
    WANDB_ENTITY=your_entity_name
    ```

2. Pass `--wandb` to any application script, e.g.:

    ```sh
    python -m delft.applications.grobidTagger date train --architecture BidLSTM --wandb
    ```

