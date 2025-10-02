package com.mdcswp.josh;

import org.cloudsimplus.allocationpolicies.VmAllocationPolicy;
import org.cloudsimplus.core.Simulation;
import org.cloudsimplus.datacenters.DatacenterSimple;
import org.cloudsimplus.hosts.Host;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/**
 * GreenDatacenter - 风力供电的数据中心
 * 直接使用风力发电数据，无能源存储
 */
public class GreenDatacenter extends DatacenterSimple {
    private static final Logger LOGGER = LoggerFactory.getLogger(GreenDatacenter.class);

    // 风力发电数据 (时间 -> 功率W)
    private TreeMap<Double, Double> windPowerMap;
    private String windDataFile;
    private double currentWindPower;
    private double lastUpdateTime;

    // 能源统计
    private double totalEnergyConsumed;
    private double totalGreenEnergyUsed;
    private double totalBrownEnergyUsed;

    // 风力数据更新间隔（秒）
    private static final double WIND_UPDATE_INTERVAL = 600.0;

    public GreenDatacenter(Simulation simulation, List<? extends Host> hostList, VmAllocationPolicy vmAllocationPolicy) {
        super(simulation, hostList, vmAllocationPolicy);
        this.windPowerMap = new TreeMap<>();
        this.currentWindPower = 0;
        this.lastUpdateTime = 0;

        // 注册时间监听器，定期更新风力数据
        simulation.addOnClockTickListener(evt -> updateWindPower(evt.getTime()));
    }

    /**
     * 设置风力数据文件
     */
    public void setWindDataFile(String filename) {
        this.windDataFile = filename;
        loadWindData();
    }

    /**
     * 加载风力发电数据
     */
    private void loadWindData() {
        if (windDataFile == null || windDataFile.isEmpty()) {
            LOGGER.warn("风力数据文件未设置，使用默认值");
            // 使用默认的恒定风力
            windPowerMap.put(0.0, 5000.0); // 5kW
            windPowerMap.put(86400.0, 5000.0); // 24小时后还是5kW
            return;
        }

        try (BufferedReader br = new BufferedReader(new FileReader(windDataFile))) {
            String line;
            boolean firstLine = true;

            while ((line = br.readLine()) != null) {
                if (firstLine) {
                    firstLine = false;
                    continue; // 跳过标题行
                }

                String[] parts = line.split(",");
                if (parts.length >= 2) {
                    double time = Double.parseDouble(parts[0].trim());
                    double power = Double.parseDouble(parts[1].trim());
                    windPowerMap.put(time, power);
                }
            }

            LOGGER.info("数据中心 {} 加载了 {} 个风力数据点", getId(), windPowerMap.size());
        } catch (IOException e) {
            LOGGER.error("加载风力数据失败: {}", e.getMessage());
            // 使用默认数据
            windPowerMap.put(0.0, 5000.0);
            windPowerMap.put(86400.0, 5000.0);
        }
    }

    /**
     * 更新当前风力功率
     */
    private void updateWindPower(double currentTime) {
        // 每隔一定时间更新一次
        if (currentTime - lastUpdateTime < WIND_UPDATE_INTERVAL && lastUpdateTime > 0) {
            return;
        }

        lastUpdateTime = currentTime;
        currentWindPower = getWindPowerAtTime(currentTime);

        LOGGER.debug("时间 {}: 数据中心 {} 风力功率更新为 {} W",
                    currentTime, getId(), currentWindPower);
    }

    /**
     * 获取指定时间的风力功率（线性插值）
     */
    private double getWindPowerAtTime(double time) {
        if (windPowerMap.isEmpty()) {
            return 0;
        }

        // 获取前后两个数据点
        Map.Entry<Double, Double> floorEntry = windPowerMap.floorEntry(time);
        Map.Entry<Double, Double> ceilingEntry = windPowerMap.ceilingEntry(time);

        if (floorEntry == null) {
            return ceilingEntry != null ? ceilingEntry.getValue() : 0;
        }
        if (ceilingEntry == null) {
            return floorEntry.getValue();
        }

        // 线性插值
        if (floorEntry.getKey().equals(time)) {
            return floorEntry.getValue();
        }

        double t1 = floorEntry.getKey();
        double t2 = ceilingEntry.getKey();
        double p1 = floorEntry.getValue();
        double p2 = ceilingEntry.getValue();

        double ratio = (time - t1) / (t2 - t1);
        return p1 + ratio * (p2 - p1);
    }

    /**
     * 获取当前可用风力功率
     */
    public double getCurrentWindPower() {
        return currentWindPower;
    }

    /**
     * 获取当前数据中心的总功耗
     */
    public double getCurrentPowerConsumption() {
        double totalPower = 0;
        for (Host host : getHostList()) {
            if (host.isActive()) {
                // 计算主机功耗
                double hostUtilization = host.getCpuPercentUtilization();
                double maxPower = 250; // 假设每台主机最大功耗250W
                double idlePower = 100; // 空闲功耗100W
                double hostPower = idlePower + (maxPower - idlePower) * hostUtilization;
                totalPower += hostPower;
            }
        }
        return totalPower;
    }

    /**
     * 检查是否有足够的风电来运行任务
     */
    public boolean canPowerTask(double requiredPower) {
        double currentConsumption = getCurrentPowerConsumption();
        double availablePower = currentWindPower - currentConsumption;
        return availablePower >= requiredPower;
    }

    /**
     * 获取风电利用率
     */
    public double getWindUtilization() {
        if (currentWindPower <= 0) {
            return 0;
        }
        double consumption = getCurrentPowerConsumption();
        return Math.min(1.0, consumption / currentWindPower);
    }

    /**
     * 获取绿色能源比例
     */
    public double getGreenEnergyRatio() {
        double consumption = getCurrentPowerConsumption();
        if (consumption <= 0) {
            return 1.0; // 没有消耗，认为是100%绿色
        }

        // 如果风电足够，则100%绿色
        if (currentWindPower >= consumption) {
            return 1.0;
        }

        // 否则返回风电占总消耗的比例
        return currentWindPower / consumption;
    }

    /**
     * 获取CPU利用率
     */
    public double getCpuUtilization() {
        double totalMips = 0;
        double usedMips = 0;

        for (Host host : getHostList()) {
            totalMips += host.getTotalMipsCapacity();
            usedMips += host.getTotalAllocatedMips();
        }

        return totalMips > 0 ? usedMips / totalMips : 0;
    }

    /**
     * 获取内存利用率
     */
    public double getRamUtilization() {
        long totalRam = 0;
        long usedRam = 0;

        for (Host host : getHostList()) {
            totalRam += host.getRam().getCapacity();
            usedRam += host.getRam().getAllocatedResource();
        }

        return totalRam > 0 ? (double) usedRam / totalRam : 0;
    }

    /**
     * 获取平均响应时间（简化计算）
     */
    public double getAvgResponseTime() {
        // 基于利用率的简单估算
        double utilization = getCpuUtilization();
        // 使用M/M/1队列模型：响应时间 = 1 / (μ - λ)
        // 这里简化为：响应时间随利用率增加而增加
        if (utilization >= 0.99) {
            return 1000; // 饱和时返回很大的值
        }
        return 10 / (1 - utilization); // 基础响应时间10秒
    }

    /**
     * 更新能源消耗统计
     */
    public void updateEnergyStatistics(double timeInterval) {
        double consumption = getCurrentPowerConsumption() * timeInterval;
        totalEnergyConsumed += consumption;

        if (currentWindPower >= consumption) {
            totalGreenEnergyUsed += consumption;
        } else {
            totalGreenEnergyUsed += currentWindPower * timeInterval;
            totalBrownEnergyUsed += (consumption - currentWindPower * timeInterval);
        }
    }

    /**
     * 获取总能耗
     */
    public double getTotalEnergyConsumed() {
        return totalEnergyConsumed;
    }

    /**
     * 获取绿色能源使用量
     */
    public double getTotalGreenEnergyUsed() {
        return totalGreenEnergyUsed;
    }

    /**
     * 获取棕色能源使用量
     */
    public double getTotalBrownEnergyUsed() {
        return totalBrownEnergyUsed;
    }

    /**
     * 获取数据中心状态摘要
     */
    public String getStatusSummary() {
        return String.format(
            "DC%d - Wind: %.1fW, Consumption: %.1fW, Green%%: %.1f%%, CPU: %.1f%%",
            getId(),
            currentWindPower,
            getCurrentPowerConsumption(),
            getGreenEnergyRatio() * 100,
            getCpuUtilization() * 100
        );
    }
}
