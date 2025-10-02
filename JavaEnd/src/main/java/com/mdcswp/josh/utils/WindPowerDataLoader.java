package com.mdcswp.josh.utils;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;
import java.util.*;

/**
 * WindPowerDataLoader - 加载风电数据
 * 支持从CSV文件加载预处理的风电时间序列数据
 * 每个数据中心对应一个风力涡轮机
 */
public class WindPowerDataLoader {
    private static final Logger LOGGER = LoggerFactory.getLogger(WindPowerDataLoader.class);

    // 存储每个涡轮机的时间序列数据
    private Map<Integer, TreeMap<Long, Double>> turbineData;

    // 时间间隔（秒）
    private long timeInterval = 600; // 默认10分钟

    // 最大功率（瓦特）
    private double maxPower = 2000000; // 2MW涡轮机

    // 数据时间范围
    private long startTime = 0;
    private long endTime = 0;

    public WindPowerDataLoader() {
        this.turbineData = new HashMap<>();
    }

    /**
     * 从CSV文件加载风电数据
     * CSV格式：timestamp,turbine_0,turbine_1,...,turbine_n
     * @param csvFilePath CSV文件路径
     * @param turbineIndices 要加载的涡轮机索引列表
     */
    public void loadFromCSV(String csvFilePath, List<Integer> turbineIndices) {
        LOGGER.info("加载风电数据: {}", csvFilePath);

        try (BufferedReader reader = new BufferedReader(new FileReader(csvFilePath))) {
            String line;
            String[] headers = null;
            int lineCount = 0;

            while ((line = reader.readLine()) != null) {
                lineCount++;

                if (lineCount == 1) {
                    // 读取表头
                    headers = line.split(",");
                    LOGGER.info("发现{}个涡轮机数据列", headers.length - 1);
                    continue;
                }

                String[] values = line.split(",");
                if (values.length < 2) {
                    continue;
                }

                try {
                    // 第一列是时间戳
                    long timestamp = Long.parseLong(values[0]);

                    // 更新时间范围
                    if (lineCount == 2) {
                        startTime = timestamp;
                    }
                    endTime = timestamp;

                    // 读取指定涡轮机的功率数据
                    for (Integer turbineIndex : turbineIndices) {
                        if (turbineIndex + 1 < values.length) {
                            double power = Double.parseDouble(values[turbineIndex + 1]);

                            // 获取或创建涡轮机的时间序列
                            TreeMap<Long, Double> timeSeries = turbineData.computeIfAbsent(
                                turbineIndex, k -> new TreeMap<>()
                            );

                            // 存储功率值（单位：瓦特）
                            timeSeries.put(timestamp, power * 1000); // 假设CSV中是kW，转换为W
                        }
                    }

                } catch (NumberFormatException e) {
                    LOGGER.debug("解析第{}行失败: {}", lineCount, e.getMessage());
                }
            }

            LOGGER.info("加载完成: {}行数据, {}个涡轮机, 时间范围[{}, {}]秒",
                       lineCount - 1, turbineData.size(), startTime, endTime);

        } catch (IOException e) {
            LOGGER.error("读取CSV文件失败: {}", e.getMessage());
        }
    }

    /**
     * 生成模拟的风电数据（用于测试）
     * @param turbineCount 涡轮机数量
     * @param duration 持续时间（秒）
     * @param interval 数据间隔（秒）
     */
    public void generateSimulatedData(int turbineCount, long duration, long interval) {
        LOGGER.info("生成模拟风电数据: {}个涡轮机, {}秒", turbineCount, duration);

        Random random = new Random(42);
        this.timeInterval = interval;
        this.startTime = 0;
        this.endTime = duration;

        for (int i = 0; i < turbineCount; i++) {
            TreeMap<Long, Double> timeSeries = new TreeMap<>();

            // 生成基础风速模式
            double baseWind = 0.3 + random.nextDouble() * 0.4; // 30-70%容量因子

            for (long t = 0; t <= duration; t += interval) {
                // 添加随机变化和日周期变化
                double hourOfDay = (t % 86400) / 3600.0;
                double dailyPattern = 0.1 * Math.sin(2 * Math.PI * hourOfDay / 24);
                double randomNoise = (random.nextDouble() - 0.5) * 0.1;

                double capacityFactor = Math.max(0, Math.min(1,
                    baseWind + dailyPattern + randomNoise));

                double power = capacityFactor * maxPower;
                timeSeries.put(t, power);
            }

            turbineData.put(i, timeSeries);
        }

        LOGGER.info("生成完成: {}个数据点/涡轮机", duration / interval + 1);
    }

    /**
     * 获取指定涡轮机在指定时间的功率
     * @param turbineId 涡轮机ID
     * @param time 时间（秒）
     * @return 功率（瓦特）
     */
    public double getPower(int turbineId, long time) {
        TreeMap<Long, Double> timeSeries = turbineData.get(turbineId);

        if (timeSeries == null) {
            LOGGER.warn("涡轮机{}没有数据", turbineId);
            return 0;
        }

        // 循环使用数据（如果超出时间范围）
        long normalizedTime = time % (endTime - startTime);
        normalizedTime += startTime;

        // 查找最近的数据点
        Map.Entry<Long, Double> floorEntry = timeSeries.floorEntry(normalizedTime);
        Map.Entry<Long, Double> ceilingEntry = timeSeries.ceilingEntry(normalizedTime);

        if (floorEntry == null) {
            return ceilingEntry != null ? ceilingEntry.getValue() : 0;
        }
        if (ceilingEntry == null) {
            return floorEntry.getValue();
        }

        // 线性插值
        if (floorEntry.getKey().equals(normalizedTime)) {
            return floorEntry.getValue();
        }

        long t1 = floorEntry.getKey();
        long t2 = ceilingEntry.getKey();
        double p1 = floorEntry.getValue();
        double p2 = ceilingEntry.getValue();

        double ratio = (double)(normalizedTime - t1) / (t2 - t1);
        return p1 + ratio * (p2 - p1);
    }

    /**
     * 获取指定涡轮机的未来功率预测
     * @param turbineId 涡轮机ID
     * @param currentTime 当前时间
     * @param horizon 预测时长（秒）
     * @param steps 预测步数
     * @return 功率预测数组
     */
    public double[] getFuturePowerPrediction(int turbineId, long currentTime,
                                            long horizon, int steps) {
        double[] prediction = new double[steps];
        long stepSize = horizon / steps;

        for (int i = 0; i < steps; i++) {
            long futureTime = currentTime + (i + 1) * stepSize;
            prediction[i] = getPower(turbineId, futureTime);
        }

        return prediction;
    }

    /**
     * 获取指定涡轮机的平均功率
     * @param turbineId 涡轮机ID
     * @param startTime 开始时间
     * @param endTime 结束时间
     * @return 平均功率（瓦特）
     */
    public double getAveragePower(int turbineId, long startTime, long endTime) {
        TreeMap<Long, Double> timeSeries = turbineData.get(turbineId);

        if (timeSeries == null) {
            return 0;
        }

        // 获取时间范围内的所有数据点
        NavigableMap<Long, Double> subMap = timeSeries.subMap(startTime, true, endTime, true);

        if (subMap.isEmpty()) {
            return 0;
        }

        double sum = subMap.values().stream().mapToDouble(Double::doubleValue).sum();
        return sum / subMap.size();
    }

    /**
     * 获取所有涡轮机的当前总功率
     * @param time 时间
     * @return 总功率（瓦特）
     */
    public double getTotalPower(long time) {
        double total = 0;
        for (Integer turbineId : turbineData.keySet()) {
            total += getPower(turbineId, time);
        }
        return total;
    }

    /**
     * 获取容量因子（实际功率/额定功率）
     * @param turbineId 涡轮机ID
     * @param time 时间
     * @return 容量因子（0-1）
     */
    public double getCapacityFactor(int turbineId, long time) {
        return getPower(turbineId, time) / maxPower;
    }

    // Getter和Setter
    public Map<Integer, TreeMap<Long, Double>> getTurbineData() {
        return turbineData;
    }

    public void setMaxPower(double maxPower) {
        this.maxPower = maxPower;
    }

    public long getTimeInterval() {
        return timeInterval;
    }

    public long getStartTime() {
        return startTime;
    }

    public long getEndTime() {
        return endTime;
    }

    public int getTurbineCount() {
        return turbineData.size();
    }

    /**
     * 获取数据统计信息
     */
    public String getStatistics() {
        StringBuilder sb = new StringBuilder();
        sb.append("风电数据统计:\n");
        sb.append(String.format("  涡轮机数量: %d\n", turbineData.size()));
        sb.append(String.format("  时间范围: %d - %d 秒\n", startTime, endTime));
        sb.append(String.format("  数据间隔: %d 秒\n", timeInterval));
        sb.append(String.format("  最大功率: %.1f MW\n", maxPower / 1e6));

        for (Map.Entry<Integer, TreeMap<Long, Double>> entry : turbineData.entrySet()) {
            double avgPower = getAveragePower(entry.getKey(), startTime, endTime);
            double avgCapacityFactor = avgPower / maxPower;
            sb.append(String.format("  涡轮机 %d: 平均功率=%.1f kW, 容量因子=%.1f%%\n",
                                   entry.getKey(), avgPower / 1000, avgCapacityFactor * 100));
        }

        return sb.toString();
    }
}