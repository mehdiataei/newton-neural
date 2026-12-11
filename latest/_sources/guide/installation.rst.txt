.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

Installation
============

``newton-neural`` is managed with `uv <https://docs.astral.sh/uv/>`__, matching Newton's tooling.

Requirements
------------

All Python dependencies are declared in ``pyproject.toml`` and installed automatically by ``uv``.

.. list-table::
   :widths: 22 28 50
   :header-rows: 1

   * - Requirement
     - Version
     - Notes
   * - Python
     - 3.11+
     - Development is pinned to 3.12 (``.python-version``).
   * - OS
     - Linux, macOS, Windows
     - See the target platforms below for supported architectures and execution modes.
   * - GPU
     - NVIDIA GPU supported by Warp and PyTorch
     - Optional. CPU execution is supported for tests, doctests, and small models.
   * - Newton
     - ``>=1.8.0`` with ``sim`` extra
     - The ``sim`` extra provides MuJoCo and MuJoCo Warp, required for recording from
       :class:`newton.solvers.SolverMuJoCo` and for :class:`~newton_neural.solvers.SolverNeRDMuJoCo`.
       See :doc:`recording` and :doc:`coupling`.
   * - Warp
     - ``>=1.17``
     -
   * - PyTorch
     - ``>=2.11``
     -
   * - NumPy
     - ``>=2``
     -

Target platforms
----------------

.. list-table::
   :widths: 25 25 50
   :header-rows: 1

   * - Platform
     - Architecture
     - Execution
   * - Linux
     - ``x86_64``, ``aarch64``
     - CPU; CUDA with a compatible NVIDIA GPU and driver.
   * - macOS 14+
     - Apple Silicon (``arm64``)
     - CPU only. Apple MPS is not supported by the Warp integration.
   * - Windows
     - ``AMD64`` / ``x86_64``
     - CPU. CUDA with a compatible NVIDIA GPU and driver is installed but not yet validated; see the note below.

.. note::

    On Windows, PyPI provides a CPU-only PyTorch wheel, while the Warp wheel includes CUDA, so ``pyproject.toml``
    takes the CUDA build of PyTorch from the PyTorch index. GPU execution has not been validated on Windows yet.
    If it fails on a Windows machine with an NVIDIA GPU, select the CPU explicitly, for example with
    ``--device cpu`` in the examples or ``device="cpu"`` when finalizing the model.

Intel macOS and Windows ARM64 are not included in the supported ``uv`` environments. The required Warp versions
do not provide Intel macOS wheels. Current Linux binary dependencies require glibc 2.28+ on ``x86_64`` and
2.34+ on ``aarch64``.

The CPU CI matrix covers Linux x86-64, Linux aarch64, Apple Silicon macOS, and Windows x86-64 with Python 3.11
and 3.12. For release tags, and on request, CI also builds the wheel, installs it with ``pip`` on each of
these platforms, and runs the tests from the installed package. Hosted runners do not validate CUDA graphs or
GPU compilation. On CPU, solvers execute eagerly by default and do not use CUDA graphs. An explicit
``compile=True`` is optional and requires a C++ compiler (``g++`` on Linux, ``clang++`` on macOS, MSVC on
Windows); it is not needed for the default CPU path.

Install from source
-------------------

Clone the repository and sync the locked environment:

.. code-block:: console

    git clone https://github.com/newton-physics/newton-neural.git
    cd newton-neural
    uv sync

Verify the installation by checking the version and running the unit tests (which run on CPU, and also on GPU if
available):

.. code-block:: console

    uv run python -c "import newton_neural; print(newton_neural.__version__)"
    uv run -m newton_neural.tests

``pyproject.toml`` resolves PyTorch wheels from the PyTorch CUDA indexes where PyPI has no CUDA build: on Linux
``aarch64`` from ``https://download.pytorch.org/whl/cu130`` and on Windows from
``https://download.pytorch.org/whl/cu132``. On Linux x86-64 and macOS, PyTorch is installed from PyPI.

Add to an existing uv project
-----------------------------

Install directly from Git:

.. code-block:: console

    uv add "newton-neural @ git+https://github.com/newton-physics/newton-neural.git"

.. note::

    ``uv`` does not propagate ``[tool.uv.sources]`` or custom indexes from dependencies. On Linux ``aarch64``
    and on Windows, configure the PyTorch CUDA indexes in your own ``pyproject.toml`` as this repository does:

    .. code-block:: toml

        [tool.uv.sources]
        torch = [
            { index = "pytorch-cu130", marker = "sys_platform == 'linux' and platform_machine == 'aarch64'" },
            { index = "pytorch-cu132", marker = "sys_platform == 'win32'" },
        ]

        [[tool.uv.index]]
        name = "pytorch-cu130"
        url = "https://download.pytorch.org/whl/cu130"
        explicit = true

        [[tool.uv.index]]
        name = "pytorch-cu132"
        url = "https://download.pytorch.org/whl/cu132"
        explicit = true

    The same holds for ``pip``, which installs the CPU-only PyTorch wheel from PyPI on Windows unless the index is
    passed, for example with ``--extra-index-url https://download.pytorch.org/whl/cu132``.

Optional viewer dependencies
----------------------------

Interactive visualization in the examples requires ``pyglet`` and ``imgui-bundle``, provided by the ``examples``
extra:

.. code-block:: console

    uv run --extra examples -m newton_neural.examples quickstart

Both the viewer packages and MuJoCo Warp are imported lazily when first used, not at ``import newton_neural``.
Running examples headless with ``--viewer null`` requires no extra dependencies. See :doc:`examples`.
On Apple Silicon, the PyTorch wheel and the viewer dependency wheels require macOS 14 or newer. CI installs the
``examples`` extra on each target OS, but interactive rendering still needs a local display and graphics driver.

Tested versions
---------------

The test suite is verified against the versions locked in ``uv.lock``: on the CPU on Linux (``x86_64`` and
``aarch64``), Apple Silicon macOS, and Windows (``x86_64``), and on NVIDIA GPUs on Linux.

.. list-table::
   :widths: 35 65
   :header-rows: 1

   * - Package
     - Locked version
   * - Python
     - 3.11 and 3.12
   * - Newton
     - 1.8.0
   * - Warp
     - 1.19.0
   * - MuJoCo / MuJoCo Warp
     - 3.17.0
   * - PyTorch
     - 2.15.0 from PyPI (Linux ``x86_64`` with CUDA; macOS ``arm64``, CPU-only) / 2.15.0+cu132 (Windows
       ``x86_64``) / 2.14.1+cu130 (Linux ``aarch64``)
