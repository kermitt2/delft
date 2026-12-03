# Models on the Hugging Face Hub

DeLFT can load its models from the [Hugging Face Hub](https://huggingface.co) as well as from disk. A model on the Hub is the directory DeLFT saves, under the same name, so getting one is a copy with nothing to rename.

## Where a model is

A model is a folder of either

- a **model repository**, one per task, holding the models of that task. It is versioned, and is the place for the models a release depends on:

    ```
    hf://sciencialab/grobid-model-header/grobid-header-BidLSTM_CRF_FEATURES-glove_840B
    hf://sciencialab/grobid-model-header@main/grobid-header-BidLSTM_CRF_FEATURES-glove_840B
    ```

- a **[bucket](https://huggingface.co/docs/hub/storage-buckets)**, the mutable, unversioned storage of the Hub, mirroring a models directory. It is the place for the models of experiments:

    ```
    hf://buckets/lfoppiano/delft-models/grobid-header-BidLSTM_CRF_FEATURES
    ```

This is the `hf://` syntax of `huggingface_hub`, the revision (`@main`, a branch, a tag or a commit) being optional and for repositories only.

The folder is named as [model names](grobid.md#model-names) says: `grobid-{task}-{architecture}`, with an optional `-{suffix}`. A repository of a task therefore holds a folder per architecture and variant of it, and only the folder that is asked for is downloaded: the models with a transformer inside weigh hundreds of megabytes each.

## Loading a model

Nothing changes in the way a model is loaded by name. When it is not in the models directory, DeLFT downloads it there first, then loads it as usual:

```python
from delft.sequenceLabelling import Sequence

model = Sequence("grobid-header-BidLSTM_CRF_FEATURES-glove_840B")
model.load()  # downloaded to data/models/sequenceLabelling/ if it is not there
```

The models published by DeLFT are named with a suffix telling what they were trained with: `grobid-header-BidLSTM_CRF_FEATURES-glove_840B` with GloVe, `grobid-header-BidLSTM_CRF_FEATURES-no_embeddings` without word embeddings (`python -m delft.applications.hub_models list header` lists them). Asking for a model without its suffix fails with an error listing the variants with one. When the Hub cannot be reached, a model downloaded before is loaded from the models directory.

This also holds for the `eval` and `tag` actions of the applications, and for GROBID, which loads models this way.

### From a given place

`load()` also takes the place of the model instead of the models directory, whatever the registry says. This is the way to load a given revision, from a private repository with a `token`, or for an application embedding DeLFT, which has the place of its models and no DeLFT directory layout:

```python
model = Sequence("grobid-header-BidLSTM_CRF_FEATURES-glove_840B", nb_workers=0)

# a repository or a bucket: the model is looked for there under its name
model.load("hf://sciencialab/grobid-model-header@main", cache_dir="~/.cache/my-application/models")

# the model itself, whatever the name given to the Sequence
model.load("hf://sciencialab/grobid-model-header@main/grobid-header-BidLSTM_CRF_FEATURES-glove_840B")

# the same, as the address bar of a browser gives it
model.load(
    "https://huggingface.co/sciencialab/grobid-model-header/tree/main/grobid-header-BidLSTM_CRF_FEATURES-glove_840B"
)

# the folder of the model anywhere in a repository, as the Hub serves its files
model.load("https://huggingface.co/owner/repository/resolve/main/experiments/2026-10/grobid-header-BidLSTM_CRF")

# an archive of the model directory, anywhere over HTTP
model.load("https://example.org/models/grobid-header-BidLSTM_CRF_FEATURES.zip")

# the model directory as a folder of files, served as they are
model.load("https://example.org/models/grobid-header-BidLSTM_CRF_FEATURES/")

# the URL of a folder: the model is its folder with the name of the model, else {name of the model}.zip
model.load("https://example.org/models/")

# the directory of a model, whatever its name
model.load("/path/to/a/model")

annotations = model.tag(texts, "json", features=features)
```

The `eval` and `tag` actions of the applications take the same places with `--input-model`, for instance to evaluate a model of an experiment that is in a bucket:

```sh
python -m delft.applications.grobidTagger header eval --architecture BidLSTM_CRF --suffix my-experiment \
    --input data/header.train --input-model hf://buckets/lfoppiano/delft-models
```

An archive is a `.zip`, `.tar.gz`, `.tgz` or `.tar` file named after the model, holding the files of the model at its root or in a single folder. `token`, when given, is sent as a bearer token.

A URL that is not the one of an archive is looked at as a local directory is: the model directory itself when it holds `config.json`, else its folder with the name of the model, else the archive `{name of the model}.zip` in it. HTTP cannot list what a folder holds, so the files of a model are asked for by their names: `config.json`, then the first of `preprocessor.json` and `preprocessor.pkl` that is there, and the first of `model.safetensors`, `model_weights.pt`, `model_weights.pth` and `model_weights.hdf5`. A text classifier trained over several folds has no such file: the weights of each of its folds are then asked for under the same names, `model_fold0.safetensors` or `model_weights_fold0.pt` and so on. The `.hdf5` file is the one of a model of DeLFT 0.4.x, trained with TensorFlow, as GROBID serves them, which is [read as it is](Install-DeLFT.md#upgrading); the `.pkl` one is the preprocessor of the models saved before, which DeLFT does not read, but applications embedding it may. A model with a transformer is refused from a folder, as its tokenizer is a folder of files named after the tokenizer: take it from an archive or from the Hub. A `/resolve/{revision}/{path}` URL of the Hub, the files of a repository as it serves them, is read as such a folder, or as an archive: this is how a model is loaded from a repository that keeps its models in folders of its own, where a reference takes the model directly under the revision.

What is downloaded goes to `cache_dir`, else to the directory the `DELFT_MODELS_DIR` environment variable names, else to `~/.cache/delft/models`. A model of a reference goes there under its name, as in a models directory. A model of a URL goes to a directory of its own under it, named after the URL (`url-` and a digest): the last segment of a URL is not the name of a model, the header models of two GROBID releases are both `.../models/header/`, and two URLs ending the same must not download over each other. `Classifier.load` does the same for text classification. Private repositories of the Hub are read with the token of `huggingface-cli login`, or the `token` argument.

### What is on disk wins, except for another revision

A model that was trained or copied into the models directory is never touched, whatever the Hub holds under that name.

A model that was downloaded records where from, in a `.hub-source` file. It is downloaded again when it is asked from somewhere else, another revision or another URL in particular, so that changing a pinned revision does not silently keep the model already there. A reference without a revision follows a branch that moves, and a URL a file that can change: use `--force` (below), or `resolve_model(..., force=True)`, to get what was published since.

## Where DeLFT looks

The `models-hub` section of `delft/resources-registry.json` tells where the models are:

```json
"models-hub": {
    "repo": "sciencialab/grobid-model-{short_name}",
    "revision": null,
    "bucket": null,
    "overrides": {}
}
```

| Key | Meaning |
|---|---|
| `repo` | Repository of the models whose name starts with `grobid-`, `{short_name}` being the task: `grobid-header-BidLSTM_CRF` is looked for in `sciencialab/grobid-model-header`. |
| `revision` | Branch, tag or commit of the repositories to take the models from. Pin it for reproducible installs. `null` follows the default branch. |
| `bucket` | Looked in when the repository does not have the model. `null` for none. |
| `overrides` | Repository of the models `repo` does not apply to, or to take from somewhere else, by their name or by the start of it up to a dash. The longest start wins. |

Every key is optional. Without the section, or with `repo` and `bucket` set to `null`, DeLFT never goes to the Hub.

## Listing and downloading models

```sh
# the models of a task
python -m delft.applications.hub_models list header

# one model
python -m delft.applications.hub_models pull header --architecture BidLSTM_CRF_FEATURES --suffix ""

# every model of an architecture, whatever the suffix
python -m delft.applications.hub_models pull header --architecture BERT_CRF

# by pattern, from a given repository and revision
python -m delft.applications.hub_models pull hf://sciencialab/grobid-model-header@main --match "*glove*"

# everything
python -m delft.applications.hub_models pull header --all
```

A task stands for its repository as the registry tells it, and with `--bucket` for the models of that task in the bucket. `pull` downloads to `data/models/sequenceLabelling` unless `--output` names another directory, skips the models already there unless `--force` is given, and refuses to download a whole repository without `--all`.

`--architecture BidLSTM_CRF` takes the model without a suffix and the ones with one, and leaves `BidLSTM_CRF_FEATURES` alone, which a pattern cannot do. `--suffix ""` selects the model without a suffix.

The same is available from Python, in `delft.utilities.hub_models`: `resolve_model`, `list_models`, `select_models` and `pull_models`.

## Publishing a model

```sh
# to the repository of its task, sciencialab/grobid-model-header with the registry above
python -m delft.applications.hub_models push grobid-header-BidLSTM_CRF_FEATURES-potion-base-8M

# to the bucket of the registry
python -m delft.applications.hub_models push grobid-header-BidLSTM_CRF_FEATURES-potion-base-8M --bucket

# a model directory, to a given place, created private if it does not exist
python -m delft.applications.hub_models push /path/to/grobid-header-BERT_CRF --to hf://my-org/my-models --private
```

The model is taken from `data/models/sequenceLabelling` unless `--input` names another directory, and published as the folder of its name, replacing the files of a previous version. It goes to the default branch of the repository: the `revision` of the registry is where models are read, often a tag. Publishing needs a token with write access, from `huggingface-cli login`.

Two things are done on the way. The pickled weights of a model saved by DeLFT 1.1.0 or earlier are converted to safetensors, unless `--keep-pickle` is given; those of a text classifier trained over several folds are converted fold by fold, `model_weights_fold0.pt` to `model_fold0.safetensors`. And the table of the models in the `README.md` of the repository or bucket is brought up to date, from the `config.json` of each model: architecture, embeddings, transformer and suffix. The table sits between two marker comments, and the rest of the README is left as it was written, so scores and notes can be added by hand. From Python: `delft.utilities.hub_publish.push_model`.

## Weights format

Models are saved and published with their weights in the [safetensors](sequence_labeling.md) format, `model.safetensors`, rather than as the pickled state dict DeLFT wrote up to 1.1.0: the Hub flags pickled weights as unsafe, since loading them runs whatever code they contain. DeLFT loads either format without being told which.
