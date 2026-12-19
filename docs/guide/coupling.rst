.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

.. currentmodule:: newton_neural.solvers

Coupling
========

Choose the solver that matches the quantity your model predicts.

* :class:`SolverNeRD` predicts the next robot state. By default it leaves other bodies
  untouched. For a floating robot you can add a single exchange of contact impulses
  with free objects or use Newton's iterative contact solver.
* :class:`SolverNeRDMuJoCo` predicts free accelerations for a fixed-base robot.
  MuJoCo Warp solves constraints and integrates the whole scene.

Couple a state prediction to free objects
-----------------------------------------

Start with a :class:`~newton_neural.predictions.PredictionStateIncrement` checkpoint
trained on the robot alone. The predicted base pose, joint positions and velocities
already account for ground support. Each control frame has one model evaluation.
The control policy supplies joint targets and is separate from the dynamics model.

Use a floating articulation whose model can predict without reading collision rows.
For example, height probes on flat ground can run alongside collision detection.
A model that needs the detected contacts cannot do this. Keep the checkpoint's
frame duration and use collision shapes with enough detection range to cover one
frame of approach. Both methods sample contact geometry on the incoming state.
They can miss fast crossings between samples.

Single exchange
^^^^^^^^^^^^^^^

With Newton's experimental ``FloatingBaseCoupling``, each world has one robot and
one or more free objects. Each object can have multiple collision shapes. Replicated
worlds must share the robot topology and the number of free objects. Object
masses and inertias can vary by world. The robot and its gravity must match
the checkpoint.

.. code-block:: python

    import newton
    from newton.solvers.experimental.coupled import FloatingBaseCoupling
    from newton_neural.solvers import SolverNeRD

    solver = SolverNeRD(
        model,
        checkpoint,
        articulation="robot",
        coupling=FloatingBaseCoupling(),
        collision_pipeline=newton.CollisionPipeline(model),
        overlap_inference=True,
    )
    solver.step(state_in, state_out, control, None, solver.nerd.frame_dt)

The solver owns the contact buffer in this example. On CUDA, collision detection and
the first stage of the object solve can run alongside prediction. To provide your own
contacts, omit both ``collision_pipeline`` and ``overlap_inference`` and pass unreduced
contacts from ``state_in`` to ``step``.

MuJoCo Warp advances the objects together, including contacts between them and
applied body forces. Newton uses the predicted motion of each robot contact point
in the solve. It applies the opposite impulse to the predicted robot, accounting
for motion of the whole robot and treating the joints along the
contact path independently. A final translation of the robot reduces residual
overlap. This is an approximation, especially for simultaneous contacts. It does
not enforce joint limits on the correction. The corrected state is the input to
the next frame. Without an object impulse the robot keeps its original prediction.

After changing object masses or inertias between episodes, call
``solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)``.
This updates MuJoCo Warp's object properties. The predictor still uses the robot
dynamics it learned during training.

To check the collision and solver capacities, request ``solver.ObservableKind.OVERFLOW``.
Its per-world flags follow ``newton.solvers.SolverMuJoCo.OverflowBits`` and MuJoCo Warp.
This is separate from ``CONTACT_ROW_OVERFLOW``, which counts dropped sensor rows.

Iterative exchange
^^^^^^^^^^^^^^^^^^

For Newton's ``SolverCoupledADMM``, make :class:`SolverNeRD` the robot entry and
assign the object's bodies and joints to a separate solver. The robot's model view
must contain one floating articulation per world. Leave collision detection and
contact exchange to the outer solver. The following uses the global body and joint
indices recorded when constructing the model.

.. code-block:: python

    from newton.solvers.experimental.coupled import SolverCoupled, SolverCoupledADMM

    entries = [
        SolverCoupled.Entry(
            "robot",
            lambda view: SolverNeRD(view, checkpoint, articulation="robot", use_cuda_graph=False),
            bodies=robot_bodies,
            joints=robot_joints,
        ),
        SolverCoupled.Entry(
            "object", newton.solvers.SolverMuJoCo, bodies=object_bodies, joints=object_joints
        ),
    ]
    config = SolverCoupledADMM.Config(
        contact_pairs=[SolverCoupledADMM.ContactPair(source="robot", destination="object")],
    )
    solver = SolverCoupledADMM(model, entries=entries, coupling=config)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    solver.prepare_contacts(contacts)
    dt = solver.solver("robot").nerd.frame_dt
    pipeline.collide(state_in, contacts, dt=dt)
    solver.step(state_in, state_out, control, contacts, dt)

Newton updates the contact forces and repeats the object solve. On each iteration
the robot entry applies the current wrenches to the same cached prediction. It
uses the full joint-space inertia and the body Jacobian at the start of the frame,
including a diagonal contribution from the implicit drives. Network history advances
once. Keep the robot entry at one substep per frame.

This resolves interactions between joints that the single exchange approximates,
but the response stays linearized during the frame. The result depends on timestep,
contact geometry, penalty and iteration count. Check penetration and object motion
on your scene before choosing between methods. Neither method trains the predictor
to handle a new sustained load.

Couple free accelerations
-------------------------

The fixed-base path splits the work between the model and MuJoCo Warp.

- The neural model predicts the robot's **free-space joint acceleration** (``joint_qdd_free``): its acceleration
  from internal dynamics, drives, and gravity *before* contacts and joint limits act.
- MuJoCo Warp computes free accelerations for the rest of the scene, substitutes the model's prediction on the
  robot's DOFs, solves contacts, joint limits, and friction for robot and objects jointly, and integrates the state.

.. mermaid::

    flowchart LR
        A["<b>MuJoCo Warp</b><br/>Free accelerations<br/>for full scene"] --> B["<b>Neural Model</b><br/>Overrides robot<br/>DOF rows"]
        B --> C["<b>MuJoCo Warp</b><br/>Solves contacts, limits,<br/>and friction jointly"]
        C --> D["<b>MuJoCo Warp</b><br/>Integrates state"]

Because the label is captured *before* constraint resolution, you record and train on the robot alone. No scene
objects are needed during training, and the trained model generalizes to arbitrary objects at deployment.

1. Record free accelerations on the robot alone
-----------------------------------------------

The snippet below uses the test fixture arm (fixed base, 6 revolute joints + 2-finger gripper, force-controlled),
then deploys it alongside a free box. For explicit Newton model construction, see ``build_model`` in
:github:`newton_neural/examples/example_coupling.py`.

.. testcode::

    import newton
    import torch

    from newton_neural.backbones import BackboneMLP
    from newton_neural.data import SamplerUniform, SimulationNewton, TrajectoryRecorder, TrajectoryWindows
    from newton_neural.models import FlashNeRD
    from newton_neural.predictions import PredictionFreeMotion
    from newton_neural.solvers import SolverNeRDMuJoCo
    from newton_neural.systems import SystemArticulation
    from newton_neural.tests import fixtures
    from newton_neural.training import LossOneStep, create_optimizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    robot = fixtures.arm_model(world_count=16, device=device)
    robot.joint_effort_limit.fill_(2.0)  # Bounds sampled joint forces [N or N*m]
    system = SystemArticulation.from_model(robot, "arm", control=("joint_f",))

    backbone = BackboneMLP(window=1)
    nerd = FlashNeRD(system, backbone=backbone, prediction=PredictionFreeMotion()).to(device)
    print(nerd.receptive_field, list(nerd.signals))

.. testoutput::

    1 ['joint_q', 'joint_qd', 'joint_f', 'joint_qdd_free']

Two differences compared to a standalone model:

- **Recorded label signal:** :class:`~newton_neural.predictions.PredictionFreeMotion` records ``joint_qdd_free``
  [rad/s² or m/s²] directly from :class:`newton.solvers.SolverMuJoCo` (requires ``substep_count=1``).
- **Single-frame history:** Free acceleration depends only on the current state and control, so
  ``BackboneMLP(window=1)`` is sufficient and recording can use independent single-step samples
  (``episode_frames=(1, 1)``):

.. testcode::

    mujoco = newton.solvers.SolverMuJoCo(robot)
    simulation = SimulationNewton(robot, mujoco, system, frame_dt=0.005)
    one = torch.ones(system.joint_dof_count, device=device)
    states = SamplerUniform({"joint_q": (-one, one), "joint_qd": (-one, one)})
    recorder = TrajectoryRecorder(
        simulation, nerd, states=states, episode_frames=(1, 1)
    )
    dataset = recorder.record("data/arm", frame_count=64)

2. Train on single frames
-------------------------

Train with ``length=0`` (one frame per window) and ``noise=0`` (default), because recorded ``joint_qdd_free`` labels
correspond strictly to the unperturbed state:

.. testcode::

    windows = TrajectoryWindows(dataset, length=0, device=device)
    nerd.fit_normalization(windows.loader(256))
    loss, optimizer = LossOneStep(), create_optimizer(nerd)
    for batch in windows.loader(256):
        optimizer.zero_grad()
        loss(nerd, batch).backward()
        optimizer.step()
    nerd.save("arm.pt")

3. Deploy in a scene with objects
---------------------------------

:class:`SolverNeRDMuJoCo` subclasses :class:`newton.solvers.SolverMuJoCo` and accepts all MuJoCo solver keyword
arguments alongside ``precision``, ``compile``, and ``use_cuda_graph`` (:doc:`performance`):

.. testcode::

    scene = fixtures.arm_with_box_model(world_count=16, device=device)  # Arm + free box
    solver = SolverNeRDMuJoCo(scene, "arm.pt", articulation="arm")

    state_0, state_1, control = scene.state(), scene.state(), scene.control()
    for _ in range(20):
        solver.step(state_0, state_1, control, None, 0.005)
        state_0, state_1 = state_1, state_0

Pass ``articulation="arm"`` so the solver binds to the robot rather than the box articulation.

.. note::

    :meth:`SolverNeRDMuJoCo.reset` restores joint coordinates to Newton model defaults and clears the model's history,
    as :meth:`SolverNeRD.reset` does. Call ``solver.reset(...)`` *before* writing custom joint states, or use
    :meth:`SimulationNewton.restart <newton_neural.data.SimulationNewton.restart>` (see :doc:`solvers`).

Requirements
------------

:class:`SolverNeRDMuJoCo` validates these requirements at construction and raises if any fail:

- Fixed-base articulation with revolute, prismatic, and fixed joints only.
- Model uses :class:`~newton_neural.predictions.PredictionFreeMotion` with ``contact_input=None``.
- MuJoCo Warp backend (``use_mujoco_cpu=False``), integrator in ``{"euler", "implicit", "implicitfast"}``,
  ``enable_sleeping=False``, actuation enabled, and no other control callback on the MuJoCo Warp model.
- Custom actuator callbacks of the MuJoCo Warp model (such as ``act_bias``) return the same forces when called
  twice with the same state, because each step evaluates the actuator forces twice (see below).
  Newton's speculative contacts (``use_speculative_contacts=True``) are supported.
- ``dt == nerd.frame_dt`` on every ``step()`` call.

How injection works inside MuJoCo Warp
--------------------------------------

MuJoCo Warp calls the control callback of its model in every step, after it computes positions and velocities and
before it computes actuation and free accelerations. :class:`SolverNeRDMuJoCo` installs a callback that evaluates
the actuator forces of the current state and sets the applied joint forces of the robot to

.. code-block:: text

    qfrc_applied = M·a - qfrc_passive + qfrc_bias - qfrc_actuator - Jᵀ·xfrc_applied

where ``a`` is the predicted free acceleration. MuJoCo Warp then sums the smooth forces to ``M·a`` and finds the
prediction as the robot's free acceleration, and its own step solves constraints and integrates. The prediction
replaces the joint forces (``control.joint_f``) and body forces (``state.body_f``) applied to the robot, which a
learned free motion already accounts for. The callback's actuator forces cancel those of the step only when both
evaluations agree, so custom actuator callbacks must not keep state that changes between calls (the built-in
actuators, such as position drives, are fine). Because the inertia couples the joints of a kinematic tree, the robot
must not share a tree with other joints. Constructing the solver takes no step, so the first ``step()`` starts from the
state it is given. The library's tests check that feeding MuJoCo Warp's own free acceleration back reproduces its
native step.
