package com.mdcswp.josh.utils;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.HashMap;
import java.util.Map;

/**
 * CarbonEmissionCalculator - 碳排放计算器
 * 计算数据中心的碳排放量，基于能源消耗和能源类型
 */
public class CarbonEmissionCalculator {
    private static final Logger LOGGER = LoggerFactory.getLogger(CarbonEmissionCalculator.class);

    // 碳排放因子（kg CO2/kWh）
    private static final double DEFAULT_CARBON_INTENSITY = 0.5; // 默认值：煤电
    private static final double NATURAL_GAS_INTENSITY = 0.35; // 天然气
    private static final double COAL_INTENSITY = 0.82; // 煤电
    private static final double NUCLEAR_INTENSITY = 0.012; // 核电
    private static final double WIND_INTENSITY = 0.011; // 风电
    private static final double SOLAR_INTENSITY = 0.041; // 太阳能

    // 每个数据中心的碳排放因子（可以根据地区不同设置）
    private Map<Integer, Double> datacenterCarbonIntensity;

    // 累计统计
    private Map<Integer, CarbonStatistics> datacenterStatistics;

    // 全局统计
    private double totalCarbonEmission = 0;
    private double totalGreenEnergyUsed = 0;
    private double totalBrownEnergyUsed = 0;

    public CarbonEmissionCalculator() {
        this.datacenterCarbonIntensity = new HashMap<>();
        this.datacenterStatistics = new HashMap<>();
    }

    /**
     * 设置数据中心的碳排放因子
     * @param datacenterId 数据中心ID
     * @param carbonIntensity 碳排放因子（kg CO2/kWh）
     */
    public void setDatacenterCarbonIntensity(int datacenterId, double carbonIntensity) {
        datacenterCarbonIntensity.put(datacenterId, carbonIntensity);
        LOGGER.info("数据中心{}碳排放因子设置为: {} kg CO2/kWh", datacenterId, carbonIntensity);
    }

    /**
     * 初始化默认碳排放因子（基于地理位置）
     * @param datacenterCount 数据中心数量
     */
    public void initializeDefaultIntensities(int datacenterCount) {
        // 模拟不同地区的碳排放因子
        double[] regionalIntensities = {
            0.45,  // 北美混合电网
            0.82,  // 中国（煤电为主）
            0.28,  // 欧洲（混合能源）
            0.35,  // 日本（天然气为主）
            0.50   // 全球平均
        };

        for (int i = 0; i < datacenterCount; i++) {
            double intensity = regionalIntensities[i % regionalIntensities.length];
            setDatacenterCarbonIntensity(i, intensity);
        }
    }

    /**
     * 计算能源消耗的碳排放
     * @param datacenterId 数据中心ID
     * @param totalEnergy 总能源消耗（kWh）
     * @param greenEnergy 绿色能源消耗（kWh）
     * @param timeInterval 时间间隔（秒）
     * @return 碳排放量（kg CO2）
     */
    public double calculateCarbonEmission(int datacenterId, double totalEnergy,
                                         double greenEnergy, double timeInterval) {
        // 计算棕色能源消耗
        double brownEnergy = Math.max(0, totalEnergy - greenEnergy);

        // 获取碳排放因子
        double carbonIntensity = datacenterCarbonIntensity.getOrDefault(datacenterId,
                                                                        DEFAULT_CARBON_INTENSITY);

        // 计算碳排放（棕色能源 × 碳排放因子）
        double carbonEmission = brownEnergy * carbonIntensity;

        // 更新统计
        updateStatistics(datacenterId, totalEnergy, greenEnergy, brownEnergy, carbonEmission);

        return carbonEmission;
    }

    /**
     * 计算瞬时碳强度
     * @param datacenterId 数据中心ID
     * @param currentPowerConsumption 当前功耗（W）
     * @param availableGreenPower 可用绿色能源功率（W）
     * @return 碳强度（kg CO2/kWh）
     */
    public double calculateCarbonIntensity(int datacenterId, double currentPowerConsumption,
                                          double availableGreenPower) {
        if (currentPowerConsumption <= 0) {
            return 0;
        }

        // 如果绿色能源足够，碳强度为绿色能源的碳强度
        if (availableGreenPower >= currentPowerConsumption) {
            return WIND_INTENSITY;
        }

        // 计算棕色能源比例
        double brownEnergyRatio = (currentPowerConsumption - availableGreenPower) /
                                 currentPowerConsumption;

        // 获取棕色能源碳排放因子
        double brownIntensity = datacenterCarbonIntensity.getOrDefault(datacenterId,
                                                                       DEFAULT_CARBON_INTENSITY);

        // 混合碳强度 = 绿色比例 × 绿色强度 + 棕色比例 × 棕色强度
        double greenRatio = availableGreenPower / currentPowerConsumption;
        return greenRatio * WIND_INTENSITY + brownEnergyRatio * brownIntensity;
    }

    /**
     * 更新统计数据
     */
    private void updateStatistics(int datacenterId, double totalEnergy, double greenEnergy,
                                 double brownEnergy, double carbonEmission) {
        CarbonStatistics stats = datacenterStatistics.computeIfAbsent(datacenterId,
                                                                     k -> new CarbonStatistics());

        stats.totalEnergyConsumed += totalEnergy;
        stats.totalGreenEnergyUsed += greenEnergy;
        stats.totalBrownEnergyUsed += brownEnergy;
        stats.totalCarbonEmission += carbonEmission;
        stats.sampleCount++;

        // 更新全局统计
        totalCarbonEmission += carbonEmission;
        totalGreenEnergyUsed += greenEnergy;
        totalBrownEnergyUsed += brownEnergy;
    }

    /**
     * 获取数据中心的碳排放统计
     */
    public CarbonStatistics getDatacenterStatistics(int datacenterId) {
        return datacenterStatistics.getOrDefault(datacenterId, new CarbonStatistics());
    }

    /**
     * 获取全局碳排放统计
     */
    public CarbonStatistics getGlobalStatistics() {
        CarbonStatistics global = new CarbonStatistics();
        global.totalCarbonEmission = totalCarbonEmission;
        global.totalGreenEnergyUsed = totalGreenEnergyUsed;
        global.totalBrownEnergyUsed = totalBrownEnergyUsed;
        global.totalEnergyConsumed = totalGreenEnergyUsed + totalBrownEnergyUsed;

        return global;
    }

    /**
     * 计算碳排放减少百分比（相对于全部使用棕色能源）
     */
    public double getCarbonReductionPercentage() {
        double actualEmission = totalCarbonEmission;
        double totalEnergy = totalGreenEnergyUsed + totalBrownEnergyUsed;

        if (totalEnergy <= 0) {
            return 0;
        }

        // 计算如果全部使用棕色能源的碳排放
        double worstCaseEmission = totalEnergy * DEFAULT_CARBON_INTENSITY;

        if (worstCaseEmission <= 0) {
            return 0;
        }

        // 计算减少的百分比
        double reduction = (worstCaseEmission - actualEmission) / worstCaseEmission;
        return Math.max(0, reduction * 100);
    }

    /**
     * 获取平均碳强度
     * @param datacenterId 数据中心ID（-1表示全局）
     * @return 平均碳强度（kg CO2/kWh）
     */
    public double getAverageCarbonIntensity(int datacenterId) {
        CarbonStatistics stats;

        if (datacenterId < 0) {
            stats = getGlobalStatistics();
        } else {
            stats = getDatacenterStatistics(datacenterId);
        }

        if (stats.totalEnergyConsumed <= 0) {
            return 0;
        }

        return stats.totalCarbonEmission / stats.totalEnergyConsumed;
    }

    /**
     * 重置统计数据
     */
    public void resetStatistics() {
        datacenterStatistics.clear();
        totalCarbonEmission = 0;
        totalGreenEnergyUsed = 0;
        totalBrownEnergyUsed = 0;
        LOGGER.info("碳排放统计已重置");
    }

    /**
     * 获取详细报告
     */
    public String getReport() {
        StringBuilder sb = new StringBuilder();
        sb.append("=== 碳排放报告 ===\n");
        sb.append(String.format("全局统计:\n"));
        sb.append(String.format("  总碳排放: %.2f kg CO2\n", totalCarbonEmission));
        sb.append(String.format("  绿色能源使用: %.2f kWh\n", totalGreenEnergyUsed));
        sb.append(String.format("  棕色能源使用: %.2f kWh\n", totalBrownEnergyUsed));
        sb.append(String.format("  碳排放减少: %.1f%%\n", getCarbonReductionPercentage()));
        sb.append(String.format("  平均碳强度: %.3f kg CO2/kWh\n", getAverageCarbonIntensity(-1)));

        sb.append("\n各数据中心统计:\n");
        for (Map.Entry<Integer, CarbonStatistics> entry : datacenterStatistics.entrySet()) {
            int dcId = entry.getKey();
            CarbonStatistics stats = entry.getValue();
            sb.append(String.format("  DC %d:\n", dcId));
            sb.append(String.format("    碳排放: %.2f kg\n", stats.totalCarbonEmission));
            sb.append(String.format("    绿能比例: %.1f%%\n", stats.getGreenEnergyRatio() * 100));
            sb.append(String.format("    碳强度: %.3f kg CO2/kWh\n", getAverageCarbonIntensity(dcId)));
        }

        return sb.toString();
    }

    /**
     * 碳排放统计内部类
     */
    public static class CarbonStatistics {
        public double totalEnergyConsumed = 0;   // 总能源消耗（kWh）
        public double totalGreenEnergyUsed = 0;  // 绿色能源使用（kWh）
        public double totalBrownEnergyUsed = 0;  // 棕色能源使用（kWh）
        public double totalCarbonEmission = 0;   // 总碳排放（kg CO2）
        public int sampleCount = 0;              // 样本数量

        public double getGreenEnergyRatio() {
            if (totalEnergyConsumed <= 0) {
                return 0;
            }
            return totalGreenEnergyUsed / totalEnergyConsumed;
        }

        public double getBrownEnergyRatio() {
            return 1 - getGreenEnergyRatio();
        }

        public double getAverageCarbonIntensity() {
            if (totalEnergyConsumed <= 0) {
                return 0;
            }
            return totalCarbonEmission / totalEnergyConsumed;
        }

        @Override
        public String toString() {
            return String.format("CarbonStats[emission=%.2f kg, green=%.1f%%, intensity=%.3f]",
                               totalCarbonEmission, getGreenEnergyRatio() * 100,
                               getAverageCarbonIntensity());
        }
    }
}