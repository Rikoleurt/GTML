#!/usr/bin/env bash
# Install the historical CPU environment alongside the project's uv environment.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
checkout=${TOGL_ROOT:-"$root/../TOGL"}
revision=8a971f1125970d16bf214b1c7b72b7e41b6ebf4a
prefix="$root/.venv-togl"
py="$prefix/bin/python"

if [ "$(uname -s)" != Darwin ]; then
    echo "This installer targets macOS. See the Linux setup in src/experiments/paper_reproduction/README.md." >&2
    exit 1
fi
if ! /usr/bin/arch -x86_64 /usr/bin/true 2>/dev/null; then
    echo "Install Rosetta 2 with /usr/sbin/softwareupdate --install-rosetta, then rerun make setup-togl." >&2
    exit 1
fi
if ! command -v conda >/dev/null; then
    echo "Install Conda and make its conda command available on PATH." >&2
    exit 1
fi
if [ ! -d "$checkout" ]; then
    if ! git -C "$root" cat-file -e "$revision^{commit}" 2>/dev/null; then
        git -C "$root" fetch origin togl-repro
    fi
    git -C "$root" worktree add --detach "$checkout" "$revision"
fi
if [ "$(git -C "$checkout" rev-parse HEAD)" != "$revision" ]; then
    echo "Expected TOGL revision $revision in $checkout. Set TOGL_ROOT to the intended checkout." >&2
    exit 1
fi
git -C "$checkout" submodule update --init
if [ ! -x "$py" ]; then
    CONDA_SUBDIR=osx-64 conda create --yes --override-channels -c conda-forge -p "$prefix" python=3.8 pip
fi
"$py" -c 'import platform, sys; assert sys.version_info[:2] == (3, 8) and platform.machine() == "x86_64"'
"$py" -m pip install 'pip==24.0' 'setuptools<60' wheel
"$py" -m pip install torch==1.8.1 numpy==1.21.6 scipy==1.7.3
"$py" -m pip install --only-binary=:all: -f https://data.pyg.org/whl/torch-1.8.0+cpu.html \
    torch-scatter==2.0.8 torch-sparse==0.6.12 torch-cluster==1.5.9 torch-spline-conv==1.2.1
"$py" -m pip install torch-geometric==1.6.3 pytorch-lightning==1.2.10 torchmetrics==0.2.0 \
    wandb==0.10.33 giotto-tda==0.4.0 python-igraph==0.8.3 networkx==2.6.3 \
    scikit-learn==0.24.2 pandas==1.3.5 dgl==0.6.1 ogb==1.3.3 tadasets==0.0.4 \
    protobuf==3.20.3 tensorboard==2.9.0 numba==0.55.2 llvmlite==0.38.1 \
    googledrivedownloader==0.4 rdflib==6.1.1 h5py==3.7.0 ase==3.22.1 matplotlib==3.7.5
(
    cd "$checkout/repos/torch_persistent_homology"
    ARCHFLAGS="-arch x86_64" "$py" -c "
import build, setuptools
options = dict(name='torch_persistent_homology', version='0.1.0', packages=['torch_persistent_homology'])
build.build(options)
setuptools.setup(script_args=['develop', '--no-deps'], **options)
"
)
TOGL_ROOT="$checkout" TOGL_PYTHON="$py" "$root/.venv/bin/python" "$root/scripts/run_experiment.py" check-togl
