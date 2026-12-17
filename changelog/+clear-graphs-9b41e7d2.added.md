Add `SimulationBase.clear_graphs()`, which drops the CUDA graphs a simulation replays, so the next frames record the solver's current settings.
