#!/bin/bash
# Submit DeLFT trainings to a SLURM cluster as one throttled job array: one array task per
# experiment, at most MAX_PARALLEL_JOBS running at once.
#
# Usage:
#   train_distributed_array.sh {train|train-eval|nfold|bert|bert-eval|license} [EMBEDDING]
#   train_distributed_array.sh sweep MODEL [--flag value[,value...] ...]
#   train_distributed_array.sh __task ...   (what sbatch runs in every array task)
#
# The standard profiles run a matrix of GROBID models by architectures (or transformers)
# with grobidTagger, `nfold` the train-eval matrix with n-fold cross-validation; `license`
# runs the license classifier. Without EMBEDDING, the models are trained without pre-trained
# word embeddings (`none`): on the character features alone for the GROBID models, with
# word embeddings learned from the training texts for the classifier. Give one, e.g.
# glove-840B, to train with pre-trained word embeddings. `sweep` runs one model over the
# cartesian product of every flag given several comma-separated values, the other flags
# being passed as they are; each task gets a --suffix built from its swept values so that
# the saved models do not overwrite each other. A boolean flag of the tagger (--wandb,
# --incremental, --multi-gpu) is given alone, without a value.
#
# EMBEDDING can also name contextual embeddings from a frozen transformer (e.g. scibert-contextual,
# see doc/embeddings.md), alone or stacked with static embeddings (glove-840B+scibert-contextual). Their vectors are computed once per corpus and cached: tasks running at
# the same time on the same corpus would each compute them. To avoid that, submit the first
# architecture of every model first, then the whole matrix once these tasks are done, e.g.
#   ARRAY_SPEC=0-43:4 train_distributed_array.sh train scibert-contextual
#
# Environment overrides:
#   MODELS             space-separated subset of the models of a standard profile
#   ARCHITECTURES      space-separated architectures (train, train-eval, license)
#   TRANSFORMERS       space-separated transformers (bert, bert-eval)
#   INCREMENTAL        when "true", add --incremental to every task of a standard profile
#   ITERATIONS         train and bert only: trainings chained in every task (default: 1). The
#                      first one trains from scratch (or incrementally with INCREMENTAL=true),
#                      every next one continues with --incremental from the copy of the
#                      previous one in ITERATION_DIR. Raise TIME_LIMIT accordingly.
#   ITERATION_DIR      with ITERATIONS > 1, where the model of every iteration is copied, as
#                      ITERATION_DIR/iter<N>/<model name>, relative to CONTAINER_WORKDIR unless
#                      absolute (default: data/models/iterations/<profile>_<timestamp>).
#                      Give the directory of an earlier run to resume it: every task goes on
#                      after the last iteration it finished there
#   TRAIN_DIR          directory of the <model>.train (or .train.gz) files to train on, in
#                      place of the latest data/sequenceLabelling/grobid/<model>/ file;
#                      relative to CONTAINER_WORKDIR unless absolute (not for license)
#   TEST_DIR           with ITERATIONS > 1, the directory of the <model>.test files, or
#                      <model>.test.gz when there is no plain one: the model of every
#                      iteration is evaluated on its file (default: no evaluation)
#   BATCH_SIZE         batch size of every task of a standard profile (default: the one
#                      grobidTagger or licenseClassifier picks for each model)
#   MAX_SEQUENCE_LENGTH  maximum sequence length of every task of a standard profile, in place
#                      of the 3000 the train profile gives header and citation (default: the
#                      one grobidTagger picks for each model; --maxlen for the license profile)
#   EXTRA_ARGS         further options for every training of a standard profile, as one string,
#                      e.g. "--max-epoch 50 --patience 10"
#   FOLD_COUNT         nfold only: folds of the cross-validation of every task (default: 10)
#   SUFFIX             appended to the model name of every task, after the one the profile
#                      or the sweep builds (train and train-eval have none by default)
#   ACTION             sweep only: the tagger action (default: train_eval)
#   WANDB              sweep only: when "false", do not add --wandb (default: true)
#   MAX_PARALLEL_JOBS  maximum number of array tasks running at once (default: 4)
#   ARRAY_SPEC         SLURM array index spec, e.g. "3,7,12-15" to re-run a few failed
#                      tasks (default: the whole matrix, "0-<N-1>")
#   DRY_RUN            when "true", print every task command instead of submitting
#   LOG_DIR            log directory (default: ~/slurm_logs/<profile>_array_<timestamp>)
#   PYTHON_BIN         interpreter to use (default: .venv/bin/python)
#
# Cluster settings, overridable the same way:
#   CONTAINER_IMAGE    enroot image; empty to run without the --container-* options
#   CONTAINER_WORKDIR  working directory of the tasks (default: the checkout of this script)
#   CONTAINER_MOUNTS   host paths mounted into the container
#   PARTITIONS         comma-separated partitions
#   CPUS_PER_TASK      CPU cores per task, for the data loading workers (default: 6)
#   MEMORY             host memory per task (default: 100G)
#   TIME_LIMIT         wall-clock limit per task (default: 1-00:00)
#   SBATCH_EXTRA       any further sbatch options, as one string

set -euo pipefail

CONTAINER_IMAGE=${CONTAINER_IMAGE-/netscratch/lfoppiano/enroot/delft-pytorch.sqsh}
# the tasks run in the checkout this script is part of, unless told otherwise
CONTAINER_WORKDIR=${CONTAINER_WORKDIR:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)}
CONTAINER_MOUNTS=${CONTAINER_MOUNTS:-"/netscratch:/netscratch,$HOME:$HOME"}
PARTITIONS=${PARTITIONS:-RTX3090,RTXA6000,RTXB6000,L40S}
CPUS_PER_TASK=${CPUS_PER_TASK:-6}
MEMORY=${MEMORY:-100G}
TIME_LIMIT=${TIME_LIMIT:-1-00:00}
SBATCH_EXTRA=${SBATCH_EXTRA:-}

MAX_PARALLEL_JOBS=${MAX_PARALLEL_JOBS:-4}
DRY_RUN=${DRY_RUN:-false}
PYTHON_BIN=${PYTHON_BIN:-.venv/bin/python}
INCREMENTAL=${INCREMENTAL:-false}
ITERATIONS=${ITERATIONS:-1}
ITERATION_DIR=${ITERATION_DIR:-}
TEST_DIR=${TEST_DIR:-}
TRAIN_DIR=${TRAIN_DIR:-}
EXTRA_ARGS=${EXTRA_ARGS:-}
FOLD_COUNT=${FOLD_COUNT:-10}
BATCH_SIZE=${BATCH_SIZE:-}
MAX_SEQUENCE_LENGTH=${MAX_SEQUENCE_LENGTH:-}
SUFFIX=${SUFFIX:-}
ACTION=${ACTION:-train_eval}
WANDB=${WANDB:-true}

usage() {
    cat >&2 <<USAGE
Usage: $0 {train|train-eval|nfold|bert|bert-eval|license} [EMBEDDING]
       $0 sweep MODEL [--flag value[,value...] ...]
EMBEDDING defaults to none, no pre-trained word embeddings.
USAGE
    exit 2
}

# the lists given in the environment, read before the arrays of the same names are set
ENV_MODELS=${MODELS:-}
ENV_ARCHITECTURES=${ARCHITECTURES:-}
ENV_TRANSFORMERS=${TRANSFORMERS:-}

# An array task is started with `__task` and the settings the submitter resolved, as
# arguments: what a task runs does not depend on the environment reaching it.
TASK_MODE=false
TASK_ARGS=()
if [[ "${1:-}" == __task ]]; then
    TASK_MODE=true
    shift
    while (($# > 0)); do
        case "$1" in
            --profile) PROFILE=$2 ;;
            --embedding) EMBEDDING=$2 ;;
            --models) read -r -a MODELS <<<"$2" ;;
            --items) read -r -a ITEMS <<<"$2" ;;
            --model) MODEL=$2 ;;
            --action) ACTION=$2 ;;
            --wandb) WANDB=$2 ;;
            --suffix) SUFFIX=$2 ;;
            --incremental) INCREMENTAL=$2 ;;
            --iterations) ITERATIONS=$2 ;;
            --iteration-dir) ITERATION_DIR=$2 ;;
            --test-dir) TEST_DIR=$2 ;;
            --train-dir) TRAIN_DIR=$2 ;;
            --extra-args) EXTRA_ARGS=$2 ;;
            --fold-count) FOLD_COUNT=$2 ;;
            --batch-size) BATCH_SIZE=$2 ;;
            --max-sequence-length) MAX_SEQUENCE_LENGTH=$2 ;;
            --python-bin) PYTHON_BIN=$2 ;;
            --) shift; TASK_ARGS=("$@"); break ;;
            *) echo "Unknown task setting: $1" >&2; exit 2 ;;
        esac
        shift 2
    done
    set -- "${TASK_ARGS[@]}"
else
    PROFILE=${1:-}
    [[ -n "$PROFILE" ]] || usage
    shift
fi

DEFAULT_ARCHITECTURES=(BidLSTM_CRF BidLSTM_CRF_FEATURES BidLSTM_ChainCRF BidLSTM_ChainCRF_FEATURES)
DEFAULT_TRANSFORMERS=(
    allenai/scibert_scivocab_cased
    allenai/scibert_scivocab_uncased
    answerdotai/ModernBERT-base
    microsoft/deberta-v3-base
    michiyasunaga/LinkBERT-base
)

# A list of a profile in the global LIST: the space-separated one given in the environment
# when there is one, else the default.
list_from_env() {
    local from_env=$1
    shift
    if [[ -n "$from_env" ]]; then
        read -r -a LIST <<<"$from_env"
    else
        LIST=("$@")
    fi
}

# A model name suffix (see delft/utilities/model_names.py) holds letters, digits, '.', '_'
# and '-', and starts with a letter or a digit.
sanitize_suffix() {
    local value=$1
    value=${value//[^A-Za-z0-9._-]/-}
    while [[ -n "$value" && ! "$value" =~ ^[A-Za-z0-9] ]]; do
        value=${value:1}
    done
    printf '%s' "$value"
}

# The --embedding option of a task, none for the embedding `none`.
embedding_option() {
    local embedding=$1
    EMBEDDING_OPTION=()
    [[ "$embedding" == none ]] || EMBEDDING_OPTION=(--embedding "$embedding")
}

# The suffix components of a task, joined with '-', $SUFFIX last.
join_suffix() {
    local joined="" part
    for part in "$@" "$SUFFIX"; do
        part=$(sanitize_suffix "$part")
        [[ -n "$part" ]] || continue
        joined+="${joined:+-}$part"
    done
    printf '%s' "$joined"
}

# What a transformer adds to the suffix: its name without its owner (ModernBERT-base for
# answerdotai/ModernBERT-base), or its whole identifier when another transformer of the
# run, given after it, has the same name: two tasks would otherwise save the same model.
transformer_suffix() {
    local transformer=$1 other
    shift
    for other in "$@"; do
        if [[ "$other" != "$transformer" && "${other##*/}" == "${transformer##*/}" ]]; then
            printf '%s' "$transformer"
            return
        fi
    done
    printf '%s' "${transformer##*/}"
}

EMBEDDING=${EMBEDDING:-none}
MODEL=${MODEL:-}
SWEEP_FLAGS=()             # the flags of the sweep, in the order given
declare -A SWEEP_VALUES=() # flag -> its values, comma-separated ("" for a boolean flag)
SWEEP_DIMENSIONS=()        # the flags with several values

# The flags of a sweep, from the arguments after the model name.
parse_sweep_flags() {
    local flag value
    while (($# > 0)); do
        flag=$1
        [[ "$flag" == --* ]] || { echo "Expected a --flag, got '$flag'" >&2; usage; }
        shift
        value=""
        if (($# > 0)) && [[ "$1" != --* ]]; then
            value=$1
            shift
        fi
        [[ -z "${SWEEP_VALUES[$flag]+set}" ]] || { echo "Flag $flag given twice" >&2; exit 2; }
        SWEEP_FLAGS+=("$flag")
        SWEEP_VALUES[$flag]=$value
        [[ "$value" != *,* ]] || SWEEP_DIMENSIONS+=("$flag")
    done
}

if [[ "$TASK_MODE" == true ]]; then
    [[ "$PROFILE" != sweep ]] || parse_sweep_flags "$@"
else
case "$PROFILE" in
    train)
        MODELS=(affiliation-address citation date funding-acknowledgement header name-citation
                name-header reference-segmenter figure table segmentation)
        list_from_env "$ENV_ARCHITECTURES" "${DEFAULT_ARCHITECTURES[@]}"
        ;;
    train-eval | nfold)
        MODELS=(affiliation-address citation date funding-acknowledgement header name-citation
                name-header reference-segmenter figure table segmentation fulltext)
        list_from_env "$ENV_ARCHITECTURES" "${DEFAULT_ARCHITECTURES[@]}"
        if [[ "$PROFILE" == nfold ]] && ! [[ "$FOLD_COUNT" =~ ^[0-9]+$ && "$FOLD_COUNT" -ge 2 ]]; then
            echo "FOLD_COUNT must be a number of folds of at least 2, got '$FOLD_COUNT'" >&2
            exit 2
        fi
        ;;
    bert)
        MODELS=(affiliation-address citation date figure funding-acknowledgement header
                name-citation name-header reference-segmenter segmentation table)
        list_from_env "$ENV_TRANSFORMERS" "${DEFAULT_TRANSFORMERS[@]}"
        ;;
    bert-eval)
        MODELS=(affiliation-address citation date figure fulltext funding-acknowledgement header
                name-citation name-header quantities reference-segmenter segmentation table
                units values)
        list_from_env "$ENV_TRANSFORMERS" "${DEFAULT_TRANSFORMERS[@]}"
        ;;
    license)
        MODELS=(license)
        list_from_env "$ENV_ARCHITECTURES" gru
        ;;
    sweep)
        MODEL=${1:-}
        [[ -n "$MODEL" && "$MODEL" != --* ]] || usage
        shift
        parse_sweep_flags "$@"
        ;;
    *)
        usage
        ;;
esac
if [[ "$PROFILE" != sweep ]]; then
    [[ $# -le 1 ]] || usage
    EMBEDDING=${1:-$EMBEDDING}
    ITEMS=("${LIST[@]}")
    if [[ "$PROFILE" != license ]]; then
        list_from_env "$ENV_MODELS" "${MODELS[@]}"
        MODELS=("${LIST[@]}")
    fi
fi
fi

if ! [[ "$ITERATIONS" =~ ^[0-9]+$ && "$ITERATIONS" -ge 1 ]]; then
    echo "ITERATIONS must be a number of trainings of at least 1, got '$ITERATIONS'" >&2
    exit 2
fi
for setting in BATCH_SIZE MAX_SEQUENCE_LENGTH; do
    value=${!setting}
    if [[ -n "$value" ]] && ! [[ "$value" =~ ^[0-9]+$ && "$value" -ge 1 ]]; then
        echo "$setting must be a number of at least 1, got '$value'" >&2
        exit 2
    fi
done
if [[ "$PROFILE" == sweep && -n "$BATCH_SIZE$MAX_SEQUENCE_LENGTH$TRAIN_DIR$EXTRA_ARGS" ]]; then
    echo "BATCH_SIZE, MAX_SEQUENCE_LENGTH, TRAIN_DIR and EXTRA_ARGS are for the standard profiles: give a sweep the flags of the tagger (--batch-size, --max-sequence-length, --input...)" >&2
    exit 2
fi
if [[ "$PROFILE" == license && -n "$TRAIN_DIR" ]]; then
    echo "TRAIN_DIR is for the GROBID models, not for the license profile" >&2
    exit 2
fi
# An option of the tagger given as a variable this script does not read would be ignored
# without a word, and noticed once the models are trained.
if [[ "$TASK_MODE" != true ]]; then
    for setting in MAX_EPOCH PATIENCE LEARNING_RATE EARLY_STOP NUM_WORKERS WINDOW_STRIDE MAXLEN \
                   INPUT_MODEL ARCHITECTURE TRANSFORMER INCREMENTAL_ITERATIONS; do
        [[ -n "${!setting:-}" ]] || continue
        case "$setting" in
            ARCHITECTURE | TRANSFORMER) hint="use ${setting}S" ;;
            MAXLEN) hint="use MAX_SEQUENCE_LENGTH" ;;
            INCREMENTAL_ITERATIONS) hint="use ITERATIONS, which also counts the first training" ;;
            *) option=${setting,,}
               hint="use EXTRA_ARGS=\"--${option//_/-} ${!setting}\", or the flag itself for a sweep" ;;
        esac
        echo "$setting is not a setting of this script and would be ignored: $hint (or unset it)" >&2
        exit 2
    done
fi
# the tasks run in CONTAINER_WORKDIR: what is relative is relative to it, here too
for setting in TRAIN_DIR TEST_DIR; do
    [[ -z "${!setting}" || "${!setting}" == /* ]] || printf -v "$setting" '%s' "$CONTAINER_WORKDIR/${!setting}"
done
if ((ITERATIONS > 1)) && [[ "$PROFILE" != train && "$PROFILE" != bert ]]; then
    echo "ITERATIONS > 1 chains plain trainings: only the train and bert profiles, not '$PROFILE'" >&2
    exit 2
fi

if [[ "$PROFILE" == sweep ]]; then
    TOTAL_TASKS=1
    for flag in "${SWEEP_DIMENSIONS[@]}"; do
        IFS=, read -r -a values <<<"${SWEEP_VALUES[$flag]}"
        TOTAL_TASKS=$((TOTAL_TASKS * ${#values[@]}))
    done
else
    TOTAL_TASKS=$((${#MODELS[@]} * ${#ITEMS[@]}))
fi

# The file `model` is trained on, in the global TRAIN_FILE, empty when there is none:
# TRAIN_DIR/<model>.train(.gz), else the one find_latest_train_file of grobidTagger picks,
# the latest <model>-YYMMDD.train(.gz), the plain file for the same date.
find_train_file() {
    local model=$1 candidate name date latest=""
    TRAIN_FILE=""
    if [[ -n "$TRAIN_DIR" ]]; then
        for candidate in "$TRAIN_DIR/$model.train" "$TRAIN_DIR/$model.train.gz"; do
            if [[ -f "$candidate" ]]; then
                TRAIN_FILE=$candidate
                return
            fi
        done
        return
    fi
    for candidate in "$CONTAINER_WORKDIR/data/sequenceLabelling/grobid/$model/$model"-*.train{,.gz}; do
        name=${candidate##*/}
        [[ -f "$candidate" && "${name#"$model"-}" =~ ^([0-9]{6})\.train(\.gz)?$ ]] || continue
        date=${BASH_REMATCH[1]}
        if [[ -z "$latest" || "$date" > "$latest" ]]; then
            latest=$date
            TRAIN_FILE=$candidate
        fi
    done
}

# Map an array index onto a training command, returned in the global CMD array. For the
# GROBID models, the global TASK_MODEL, TASK_ARCHITECTURE and TASK_SUFFIX also name the
# model the command saves, data/models/sequenceLabelling/$MODEL_DIR_NAME.
build_task_command() {
    local index=$1

    if ((index < 0 || index >= TOTAL_TASKS)); then
        echo "Invalid array task index: $index (matrix has $TOTAL_TASKS tasks)" >&2
        exit 1
    fi

    if [[ "$PROFILE" == sweep ]]; then
        build_sweep_command "$index"
        return
    fi

    local model=${MODELS[$((index / ${#ITEMS[@]}))]}
    local item=${ITEMS[$((index % ${#ITEMS[@]}))]}
    local extra_args=() more_args=()
    read -r -a more_args <<<"$EXTRA_ARGS"
    [[ "$INCREMENTAL" != true ]] || extra_args+=(--incremental)

    embedding_option "$EMBEDDING"
    if [[ "$PROFILE" == license ]]; then
        [[ -z "$BATCH_SIZE" ]] || extra_args+=(--batch-size "$BATCH_SIZE")
        [[ -z "$MAX_SEQUENCE_LENGTH" ]] || extra_args+=(--maxlen "$MAX_SEQUENCE_LENGTH")
        CMD=("$PYTHON_BIN" -m delft.applications.licenseClassifier train
             --architecture "$item" "${EMBEDDING_OPTION[@]}" "${extra_args[@]}" "${more_args[@]}")
        return
    fi

    local action=train
    if [[ "$PROFILE" == train-eval || "$PROFILE" == nfold || "$PROFILE" == bert-eval ]]; then
        action=train_eval
        extra_args+=(--wandb)
    fi
    [[ "$PROFILE" != nfold ]] || extra_args+=(--fold-count "$FOLD_COUNT")

    # The largest models (header and its flavours, citation) need more data loading workers;
    # for plain training they also get a longer sequence window, unless MAX_SEQUENCE_LENGTH
    # sets the one of every task.
    if [[ "$model" == header || "$model" == header-* || "$model" == citation ]]; then
        extra_args+=(--num-workers 6)
        [[ "$PROFILE" != train || -n "$MAX_SEQUENCE_LENGTH" ]] || extra_args+=(--max-sequence-length 3000)
    fi
    [[ -z "$MAX_SEQUENCE_LENGTH" ]] || extra_args+=(--max-sequence-length "$MAX_SEQUENCE_LENGTH")
    [[ -z "$BATCH_SIZE" ]] || extra_args+=(--batch-size "$BATCH_SIZE")
    if [[ -n "$TRAIN_DIR" ]]; then
        find_train_file "$model"
        if [[ -z "$TRAIN_FILE" ]]; then
            echo "No $TRAIN_DIR/$model.train(.gz) to train $model on" >&2
            exit 2
        fi
        extra_args+=(--input "$TRAIN_FILE")
    fi

    CMD=("$PYTHON_BIN" -m delft.applications.grobidTagger "$model" "$action")
    local suffix
    if [[ "$PROFILE" == bert || "$PROFILE" == bert-eval ]]; then
        # one model directory per transformer: grobid-header-BERT_CRF-ModernBERT-base
        suffix=$(join_suffix "$(transformer_suffix "$item" "${ITEMS[@]}")")
        CMD+=(--architecture BERT_CRF --transformer "$item")
        TASK_ARCHITECTURE=BERT_CRF
    else
        suffix=$(join_suffix)
        CMD+=(--architecture "$item" "${EMBEDDING_OPTION[@]}")
        TASK_ARCHITECTURE=$item
    fi
    [[ -z "$suffix" ]] || CMD+=(--suffix "$suffix")
    CMD+=("${extra_args[@]}" "${more_args[@]}")
    TASK_MODEL=$model
    TASK_SUFFIX=$suffix
    # the name build_model_name in delft/utilities/model_names.py gives, without --output
    MODEL_DIR_NAME="grobid-${model}-${TASK_ARCHITECTURE}${suffix:+-$suffix}"
}

# The training command of iteration `iter` of the task CMD was built for, in the global
# ITER_CMD array: every iteration after the first continues from the copy of the previous one,
# and not from data/models/sequenceLabelling, which another run may have written since.
build_iteration_command() {
    local iter=$1
    ITER_CMD=("${CMD[@]}")
    ((iter > 0)) || return 0
    [[ " ${CMD[*]} " == *" --incremental "* ]] || ITER_CMD+=(--incremental)
    ITER_CMD+=(--input-model "$ITERATION_DIR/iter$((iter - 1))")
}

# The first iteration the task has not finished in ITERATION_DIR, in the global
# FIRST_ITERATION: 0 for a new run. A copy is put in place once complete, so one that is
# there is a finished iteration.
find_first_iteration() {
    FIRST_ITERATION=0
    while ((FIRST_ITERATION < ITERATIONS)) && [[ -d "$ITERATION_DIR/iter$FIRST_ITERATION/$MODEL_DIR_NAME" ]]; do
        FIRST_ITERATION=$((FIRST_ITERATION + 1))
    done
}

# The test file of the task in the global TEST_FILE: TEST_DIR/<model>.test, else
# TEST_DIR/<model>.test.gz (the reader of DeLFT decompresses a .gz file), else empty.
find_test_file() {
    TEST_FILE=""
    local candidate
    for candidate in "$TEST_DIR/$TASK_MODEL.test" "$TEST_DIR/$TASK_MODEL.test.gz"; do
        if [[ -f "$candidate" ]]; then
            TEST_FILE=$candidate
            return
        fi
    done
}

# The evaluation of the copy of iteration `iter` of the task on TEST_FILE, in the global
# EVAL_CMD array.
build_eval_command() {
    local iter=$1
    EVAL_CMD=("$PYTHON_BIN" -m delft.applications.grobidTagger "$TASK_MODEL" eval
              --architecture "$TASK_ARCHITECTURE")
    [[ -z "$TASK_SUFFIX" ]] || EVAL_CMD+=(--suffix "$TASK_SUFFIX")
    EVAL_CMD+=(--input "$TEST_FILE" --input-model "$ITERATION_DIR/iter$iter")
}

# Run the ITERATIONS trainings of task `index`, copying and evaluating the model of each.
run_iterations() {
    local index=$1 iter status copy
    local label="task $index/$((TOTAL_TASKS - 1))"
    local saved="data/models/sequenceLabelling/$MODEL_DIR_NAME"
    find_first_iteration
    if ((FIRST_ITERATION > 0)); then
        echo ">>> [$label] $FIRST_ITERATION of $ITERATIONS iterations already in $ITERATION_DIR, not run again"
    fi
    for ((iter = FIRST_ITERATION; iter < ITERATIONS; iter++)); do
        build_iteration_command "$iter"
        echo ">>> [$label iter $iter/$((ITERATIONS - 1))] ${ITER_CMD[*]}"
        status=0
        "${ITER_CMD[@]}" || status=$?
        if ((status != 0)); then
            echo ">>> [$label iter $iter] training failed ($status)" >&2
            return "$status"
        fi

        echo ">>> [$label iter $iter] copy $saved to $ITERATION_DIR/iter$iter/"
        copy="$ITERATION_DIR/iter$iter/$MODEL_DIR_NAME"
        mkdir -p "$ITERATION_DIR/iter$iter"
        rm -rf "$copy.partial"
        cp -r "$saved" "$copy.partial"
        mv "$copy.partial" "$copy"

        [[ -n "$TEST_DIR" ]] || continue
        find_test_file
        if [[ -z "$TEST_FILE" ]]; then
            echo ">>> [$label iter $iter] no $TEST_DIR/$TASK_MODEL.test(.gz), not evaluated"
            continue
        fi
        build_eval_command "$iter"
        echo ">>> [$label iter $iter] evaluation: ${EVAL_CMD[*]}"
        # a failed evaluation leaves the trained models usable: noted, not fatal
        "${EVAL_CMD[@]}" || echo ">>> [$label iter $iter] evaluation failed ($?)" >&2
    done
}

# The command of task `index` of a sweep: the index is decomposed over the dimensions, the
# first one given varying slowest.
build_sweep_command() {
    local index=$1
    local -A chosen=()
    local flag values dimension value transformers
    for ((dimension = ${#SWEEP_DIMENSIONS[@]} - 1; dimension >= 0; dimension--)); do
        flag=${SWEEP_DIMENSIONS[$dimension]}
        IFS=, read -r -a values <<<"${SWEEP_VALUES[$flag]}"
        chosen[$flag]=${values[$((index % ${#values[@]}))]}
        index=$((index / ${#values[@]}))
    done

    CMD=("$PYTHON_BIN" -m delft.applications.grobidTagger "$MODEL" "$ACTION")
    local suffix_parts=()
    for flag in "${SWEEP_FLAGS[@]}"; do
        if [[ -n "${chosen[$flag]+set}" ]]; then
            value=${chosen[$flag]}
            case "$flag" in
                --architecture) ;; # already in the model name
                --transformer)
                    IFS=, read -r -a transformers <<<"${SWEEP_VALUES[$flag]}"
                    suffix_parts+=("$(transformer_suffix "$value" "${transformers[@]}")")
                    ;;
                --embedding) suffix_parts+=("$([[ "$value" == none ]] && echo no-embedding || echo "$value")") ;;
                *) suffix_parts+=("${flag//-/}$value") ;;
            esac
        else
            value=${SWEEP_VALUES[$flag]}
        fi
        # no --embedding at all trains without word embeddings
        [[ "$flag" == --embedding && "$value" == none ]] && continue
        CMD+=("$flag")
        [[ -z "$value" ]] || CMD+=("$value")
    done
    local suffix
    suffix=$(join_suffix "${suffix_parts[@]}")
    [[ -z "$suffix" ]] || CMD+=(--suffix "$suffix")
    if [[ "$WANDB" != false && -z "${SWEEP_VALUES[--wandb]+set}" ]]; then
        CMD+=(--wandb)
    fi
}

# Running as an array task: resolve our index and hand over to the training.
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    build_task_command "$SLURM_ARRAY_TASK_ID"
    if ((ITERATIONS > 1)); then
        run_iterations "$SLURM_ARRAY_TASK_ID"
        exit $?
    fi
    echo ">>> [task $SLURM_ARRAY_TASK_ID/$((TOTAL_TASKS - 1))] ${CMD[*]}"
    exec "${CMD[@]}"
fi

# Running on the login node: submit the array.
ARRAY_SPEC=${ARRAY_SPEC:-"0-$((TOTAL_TASKS - 1))"}
RUN_NAME="${PROFILE}${MODEL:+_$MODEL}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

if ((ITERATIONS > 1)); then
    ITERATION_DIR=${ITERATION_DIR:-"data/models/iterations/${RUN_NAME}_$TIMESTAMP"}
    [[ "$ITERATION_DIR" == /* ]] || ITERATION_DIR="$CONTAINER_WORKDIR/$ITERATION_DIR"
fi

# What the run is made of, before any GPU is used: the settings, the training file of every
# model, and the models under git a training from scratch replaces.
print_settings() {
    echo "Settings: embedding $EMBEDDING, suffix ${SUFFIX:-(none)}, batch size ${BATCH_SIZE:-(default of each model)}," \
         "max sequence length ${MAX_SEQUENCE_LENGTH:-(default of each model)}, incremental $INCREMENTAL," \
         "iterations $ITERATIONS, time limit $TIME_LIMIT${EXTRA_ARGS:+, extra options $EXTRA_ARGS}"
    [[ "$PROFILE" != license ]] || return 0

    local model missing=() i
    echo "Training data:"
    for model in "${MODELS[@]}"; do
        find_train_file "$model"
        printf '  %-26s %s\n' "$model" "${TRAIN_FILE:-MISSING}"
        [[ -n "$TRAIN_FILE" ]] || missing+=("$model")
    done
    if ((${#missing[@]} > 0)); then
        echo "No training file for: ${missing[*]} (looked in ${TRAIN_DIR:-$CONTAINER_WORKDIR/data/sequenceLabelling/grobid/<model>})" >&2
        # a default list of models can hold some without data: only their own tasks fail
        [[ -z "$ENV_MODELS$TRAIN_DIR" ]] || exit 2
    fi

    [[ "$INCREMENTAL" != true ]] || return 0
    for ((i = 0; i < TOTAL_TASKS; i++)); do
        build_task_command "$i"
        if [[ -n "$(git -C "$CONTAINER_WORKDIR" ls-files -- "data/models/sequenceLabelling/$MODEL_DIR_NAME" 2>/dev/null)" ]]; then
            echo "Warning: task $i replaces $MODEL_DIR_NAME, a model committed in git: another SUFFIX keeps it" >&2
        fi
    done
}
[[ "$PROFILE" == sweep ]] || print_settings

if [[ "$DRY_RUN" == true ]]; then
    echo "Profile '$PROFILE'${MODEL:+ on $MODEL}: $TOTAL_TASKS tasks (array spec: $ARRAY_SPEC)"
    if ((ITERATIONS > 1)); then
        echo "$ITERATIONS iterations per task, copied to $ITERATION_DIR/iter<N>${TEST_DIR:+, evaluated on $TEST_DIR/<model>.test(.gz)}"
    fi
    for ((i = 0; i < TOTAL_TASKS; i++)); do
        build_task_command "$i"
        if ((ITERATIONS == 1)); then
            printf '%3d  %s\n' "$i" "${CMD[*]}"
            continue
        fi
        find_first_iteration
        ((FIRST_ITERATION == 0)) || printf '%3d    (%d of %d iterations already done, not run again)\n' "$i" "$FIRST_ITERATION" "$ITERATIONS"
        for ((iter = FIRST_ITERATION; iter < ITERATIONS; iter++)); do
            build_iteration_command "$iter"
            printf '%3d.%d  %s\n' "$i" "$iter" "${ITER_CMD[*]}"
            [[ -n "$TEST_DIR" ]] || continue
            find_test_file
            if [[ -n "$TEST_FILE" ]]; then
                build_eval_command "$iter"
                printf '%3d.%d  %s\n' "$i" "$iter" "${EVAL_CMD[*]}"
            else
                printf '%3d.%d  (no %s, not evaluated)\n' "$i" "$iter" "$TEST_DIR/$TASK_MODEL.test(.gz)"
            fi
        done
    done
    exit 0
fi

LOG_DIR=${LOG_DIR:-"${HOME}/slurm_logs/${RUN_NAME}_array_$TIMESTAMP"}
mkdir -p "$LOG_DIR"

SBATCH_OPTS=()
if [[ -n "$CONTAINER_IMAGE" ]]; then
    SBATCH_OPTS+=(--container-image="$CONTAINER_IMAGE"
                  --container-workdir="$CONTAINER_WORKDIR"
                  --container-mounts="$CONTAINER_MOUNTS")
fi
# shellcheck disable=SC2206  # SBATCH_EXTRA is a string of options to split on spaces
SBATCH_OPTS+=(--export=ALL
              --cpus-per-task="$CPUS_PER_TASK"
              --mem="$MEMORY"
              -p "$PARTITIONS"
              --gpus=1
              --nodes=1
              --time="$TIME_LIMIT"
              --job-name="delft_$RUN_NAME"
              --array="${ARRAY_SPEC}%${MAX_PARALLEL_JOBS}"
              --output="$LOG_DIR/%A_%a.log"
              --error="$LOG_DIR/%A_%a.log"
              $SBATCH_EXTRA)

# the settings of the tasks, resolved here once: a task reads nothing from the environment
TASK_ARGS=(--profile "$PROFILE" --suffix "$SUFFIX" --python-bin "$PYTHON_BIN")
if [[ "$PROFILE" == sweep ]]; then
    TASK_ARGS+=(--model "$MODEL" --action "$ACTION" --wandb "$WANDB" --)
    for flag in "${SWEEP_FLAGS[@]}"; do
        TASK_ARGS+=("$flag")
        [[ -z "${SWEEP_VALUES[$flag]}" ]] || TASK_ARGS+=("${SWEEP_VALUES[$flag]}")
    done
else
    TASK_ARGS+=(--embedding "$EMBEDDING" --models "${MODELS[*]}" --items "${ITEMS[*]}" --incremental "$INCREMENTAL" --fold-count "$FOLD_COUNT"
                --iterations "$ITERATIONS" --iteration-dir "$ITERATION_DIR" --test-dir "$TEST_DIR"
                --batch-size "$BATCH_SIZE" --max-sequence-length "$MAX_SEQUENCE_LENGTH"
                --train-dir "$TRAIN_DIR" --extra-args "$EXTRA_ARGS")
fi

job_id=$(sbatch --parsable "${SBATCH_OPTS[@]}" "$(readlink -f "$0")" __task "${TASK_ARGS[@]}" | cut -d';' -f1)

echo "Submitted array $job_id: tasks $ARRAY_SPEC of $TOTAL_TASKS (max $MAX_PARALLEL_JOBS concurrent)"
echo "Logs:    $LOG_DIR"
((ITERATIONS == 1)) || echo "Models:  $ITERATION_DIR/iter<N> ($ITERATIONS iterations per task)"
echo "Monitor: squeue -j $job_id"
