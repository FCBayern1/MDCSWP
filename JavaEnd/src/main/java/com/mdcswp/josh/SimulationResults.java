package com.mdcswp.josh;

import java.util.Map;
import java.util.HashMap;

/**
 * 包含所有仿真结果类的文件
 * 这些类用于通过py4j传输结果给Python端
 */

/**
 * GlobalStepResult - 全局步进结果
 */
class GlobalStepResult {
    private final GlobalObservationState observation;
    private final double reward;
    private final boolean terminated;
    private final boolean truncated;
    private final Map<String, Object> info;

    public GlobalStepResult(GlobalObservationState observation, double reward,
                           boolean terminated, boolean truncated, Map<String, Object> info) {
        this.observation = observation;
        this.reward = reward;
        this.terminated = terminated;
        this.truncated = truncated;
        this.info = info != null ? info : new HashMap<>();
    }

    public GlobalObservationState getObservation() {
        return observation;
    }

    public double getReward() {
        return reward;
    }

    public boolean isTerminated() {
        return terminated;
    }

    public boolean isTruncated() {
        return truncated;
    }

    public Map<String, Object> getInfo() {
        return info;
    }

    public double getWindUtilization() {
        return info.containsKey("wind_utilization") ?
               (double) info.get("wind_utilization") : 0.0;
    }

    public boolean isSuccess() {
        return info.containsKey("success") ?
               (boolean) info.get("success") : false;
    }
}

/**
 * LocalStepResult - 本地步进结果
 */
class LocalStepResult {
    private final LocalObservationState observation;
    private final double reward;
    private final boolean terminated;
    private final boolean truncated;
    private final Map<String, Object> info;

    public LocalStepResult(LocalObservationState observation, double reward,
                          boolean terminated, boolean truncated, Map<String, Object> info) {
        this.observation = observation;
        this.reward = reward;
        this.terminated = terminated;
        this.truncated = truncated;
        this.info = info != null ? info : new HashMap<>();
    }

    public LocalObservationState getObservation() {
        return observation;
    }

    public double getReward() {
        return reward;
    }

    public boolean isTerminated() {
        return terminated;
    }

    public boolean isLocalDone() {
        return terminated;
    }

    public boolean isTruncated() {
        return truncated;
    }

    public Map<String, Object> getInfo() {
        return info;
    }
}

// SimulationStepInfo 和 VmAllocationPolicyCustom 已移至独立文件