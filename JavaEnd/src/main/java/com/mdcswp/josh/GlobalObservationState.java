package com.mdcswp.josh;

import java.util.Arrays;

/**
 * GlobalObservationState - 全局观察状态
 * 用于传递给Python端的全局环境状态信息
 */
public class GlobalObservationState {
    // 数据中心状态
    private double[] dcWindPower;        // 各数据中心风力功率
    private double[] dcPowerConsumption; // 各数据中心能耗
    private double[] dcUtilization;      // 各数据中心CPU利用率
    private int[] dcQueueLength;         // 各数据中心队列长度
    private double[] dcGreenRatio;       // 各数据中心绿色能源比例
    private double[] dcAvgResponseTime;  // 各数据中心平均响应时间

    // 下一个任务特征
    private double nextCloudletMI;       // 下一个任务的计算量
    private int nextCloudletPEs;         // 下一个任务所需的PE数
    private double nextCloudletLength;   // 下一个任务的长度

    // 全局统计
    private int totalPendingCloudlets;   // 总待处理任务数
    private double globalGreenRatio;     // 全局绿色能源比例
    private double globalUtilization;    // 全局利用率

    // 构造函数
    public GlobalObservationState() {
        // 默认构造函数
    }

    // Getter和Setter方法 - py4j需要标准的getter/setter

    public double[] getDcWindPower() {
        return dcWindPower;
    }

    public void setDcWindPower(double[] dcWindPower) {
        this.dcWindPower = dcWindPower;
    }

    public double[] getDcPowerConsumption() {
        return dcPowerConsumption;
    }

    public void setDcPowerConsumption(double[] dcPowerConsumption) {
        this.dcPowerConsumption = dcPowerConsumption;
    }

    public double[] getDcUtilization() {
        return dcUtilization;
    }

    public void setDcUtilization(double[] dcUtilization) {
        this.dcUtilization = dcUtilization;
    }

    public int[] getDcQueueLength() {
        return dcQueueLength;
    }

    public void setDcQueueLength(int[] dcQueueLength) {
        this.dcQueueLength = dcQueueLength;
    }

    public double[] getDcGreenRatio() {
        return dcGreenRatio;
    }

    public void setDcGreenRatio(double[] dcGreenRatio) {
        this.dcGreenRatio = dcGreenRatio;
    }

    public double[] getDcAvgResponseTime() {
        return dcAvgResponseTime;
    }

    public void setDcAvgResponseTime(double[] dcAvgResponseTime) {
        this.dcAvgResponseTime = dcAvgResponseTime;
    }

    public double getNextCloudletMI() {
        return nextCloudletMI;
    }

    public void setNextCloudletMI(double nextCloudletMI) {
        this.nextCloudletMI = nextCloudletMI;
    }

    public int getNextCloudletPEs() {
        return nextCloudletPEs;
    }

    public void setNextCloudletPEs(int nextCloudletPEs) {
        this.nextCloudletPEs = nextCloudletPEs;
    }

    public double getNextCloudletLength() {
        return nextCloudletLength;
    }

    public void setNextCloudletLength(double nextCloudletLength) {
        this.nextCloudletLength = nextCloudletLength;
    }

    public int getTotalPendingCloudlets() {
        return totalPendingCloudlets;
    }

    public void setTotalPendingCloudlets(int totalPendingCloudlets) {
        this.totalPendingCloudlets = totalPendingCloudlets;
    }

    public double getGlobalGreenRatio() {
        return globalGreenRatio;
    }

    public void setGlobalGreenRatio(double globalGreenRatio) {
        this.globalGreenRatio = globalGreenRatio;
    }

    public double getGlobalUtilization() {
        return globalUtilization;
    }

    public void setGlobalUtilization(double globalUtilization) {
        this.globalUtilization = globalUtilization;
    }

    /**
     * 转换为扁平化数组（用于神经网络输入）
     */
    public double[] toFlatArray() {
        int dcCount = dcWindPower != null ? dcWindPower.length : 0;
        int totalSize = dcCount * 6 + 6; // 6个DC数组 + 6个标量值

        double[] flat = new double[totalSize];
        int index = 0;

        // 复制数据中心数组
        if (dcWindPower != null) {
            System.arraycopy(dcWindPower, 0, flat, index, dcCount);
            index += dcCount;
        }
        if (dcPowerConsumption != null) {
            System.arraycopy(dcPowerConsumption, 0, flat, index, dcCount);
            index += dcCount;
        }
        if (dcUtilization != null) {
            System.arraycopy(dcUtilization, 0, flat, index, dcCount);
            index += dcCount;
        }
        if (dcQueueLength != null) {
            for (int i = 0; i < dcCount; i++) {
                flat[index++] = dcQueueLength[i];
            }
        }
        if (dcGreenRatio != null) {
            System.arraycopy(dcGreenRatio, 0, flat, index, dcCount);
            index += dcCount;
        }
        if (dcAvgResponseTime != null) {
            System.arraycopy(dcAvgResponseTime, 0, flat, index, dcCount);
            index += dcCount;
        }

        // 添加标量值
        flat[index++] = nextCloudletMI;
        flat[index++] = nextCloudletPEs;
        flat[index++] = nextCloudletLength;
        flat[index++] = totalPendingCloudlets;
        flat[index++] = globalGreenRatio;
        flat[index++] = globalUtilization;

        return flat;
    }

    @Override
    public String toString() {
        return String.format(
            "GlobalObservationState{dcCount=%d, pendingCloudlets=%d, globalGreenRatio=%.2f%%, globalUtil=%.2f%%}",
            dcWindPower != null ? dcWindPower.length : 0,
            totalPendingCloudlets,
            globalGreenRatio * 100,
            globalUtilization * 100
        );
    }
}
