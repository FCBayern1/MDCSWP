package com.mdcswp.josh;

import lombok.Getter;

/**
 * Represents the result of executing one simulation step, conforming to the
 * Gymnasium API's expected return tuple (observation, reward, terminated,
 * truncated, info).
 */
@Getter
public class SimulationStepResult {
    private final LocalObservationState observation;
    private final double reward;
    private final boolean terminated;
    private final boolean truncated;
    private final SimulationStepInfo info;

    public SimulationStepResult(LocalObservationState observation, double reward, boolean terminated, boolean truncated,
                                SimulationStepInfo info) {
        this.observation = observation;
        this.reward = reward;
        this.terminated = terminated;
        this.truncated = truncated;
        this.info = info;
    }

    @Override
    public String toString() {
        return "SimulationStepResult{" +
                "local observation=" + observation +
                ", reward=" + reward +
                ", terminated=" + terminated +
                ", truncated=" + truncated +
                ", info=" + info.toString() +
                '}';
    }
}
