package com.mdcswp.josh;

import org.cloudsimplus.cloudlets.Cloudlet;
import org.cloudsimplus.core.CloudSimEntity;
import org.cloudsimplus.core.CloudSimPlus;
import org.cloudsimplus.core.Simulation;
import org.cloudsimplus.core.events.SimEvent;
import org.cloudsimplus.datacenters.Datacenter;
import org.cloudsimplus.vms.Vm;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.*;

/**
 * GlobalBroker - 全局任务调度器
 * 负责在多个数据中心之间分配任务
 * 继承CloudSimEntity而不是DatacenterBrokerSimple
 */
public class GlobalBroker extends CloudSimEntity {
    private static final Logger LOGGER = LoggerFactory.getLogger(GlobalBroker.class);

    private List<GreenDatacenter> datacenters;
    private Map<Integer, Queue<Cloudlet>> datacenterQueues;
    private Map<Cloudlet, Integer> cloudletDatacenterMap;

    // 统计信息
    private int totalAssignments;
    private int successfulAssignments;
    private Map<Integer, Integer> datacenterAssignmentCount;

    public GlobalBroker(CloudSimPlus simulation, List<GreenDatacenter> datacenters) {
        super(simulation);
        this.datacenters = datacenters;
        this.datacenterQueues = new HashMap<>();
        this.cloudletDatacenterMap = new HashMap<>();
        this.datacenterAssignmentCount = new HashMap<>();

        // 为每个数据中心初始化队列
        for (int i = 0; i < datacenters.size(); i++) {
            datacenterQueues.put(i, new LinkedList<>());
            datacenterAssignmentCount.put(i, 0);
        }

        LOGGER.info("全局Broker初始化，管理 {} 个数据中心", datacenters.size());
    }

    /**
     * 将任务分配到指定的数据中心
     */
    public boolean assignToDatacenter(Cloudlet cloudlet, int datacenterIndex) {
        if (datacenterIndex < 0 || datacenterIndex >= datacenters.size()) {
            LOGGER.warn("无效的数据中心索引: {}", datacenterIndex);
            return false;
        }

        GreenDatacenter targetDc = datacenters.get(datacenterIndex);
        totalAssignments++;

        // 检查数据中心状态
        if (!isDatacenterAvailable(targetDc)) {
            LOGGER.debug("数据中心 {} 不可用", datacenterIndex);
            return false;
        }

        // 将任务添加到对应数据中心的队列
        datacenterQueues.get(datacenterIndex).offer(cloudlet);
        cloudletDatacenterMap.put(cloudlet, datacenterIndex);
        datacenterAssignmentCount.merge(datacenterIndex, 1, Integer::sum);
        successfulAssignments++;

        LOGGER.debug("任务 {} 分配到数据中心 {}", cloudlet.getId(), datacenterIndex);
        return true;
    }

    /**
     * 获取最佳数据中心（基于多个因素）
     */
    public int selectBestDatacenter(Cloudlet cloudlet) {
        double bestScore = Double.NEGATIVE_INFINITY;
        int bestIndex = -1;

        for (int i = 0; i < datacenters.size(); i++) {
            GreenDatacenter dc = datacenters.get(i);
            double score = calculateDatacenterScore(dc, cloudlet);

            if (score > bestScore) {
                bestScore = score;
                bestIndex = i;
            }
        }

        return bestIndex;
    }

    /**
     * 计算数据中心得分（用于选择）
     */
    private double calculateDatacenterScore(GreenDatacenter dc, Cloudlet cloudlet) {
        double score = 0;

        // 1. 风能可用性（权重最高）
        double greenRatio = dc.getGreenEnergyRatio();
        score += greenRatio * 100;

        // 2. CPU利用率（避免过载）
        double cpuUtil = dc.getCpuUtilization();
        if (cpuUtil < 0.8) {
            score += (1 - cpuUtil) * 50;
        } else {
            score -= (cpuUtil - 0.8) * 100; // 超过80%利用率扣分
        }

        // 3. 队列长度（负载均衡）
        int queueLength = getDatacenterQueueLength(dc);
        score -= queueLength * 10;

        // 4. 预估响应时间
        double responseTime = dc.getAvgResponseTime();
        score -= responseTime * 0.5;

        return score;
    }

    /**
     * 检查数据中心是否可用
     */
    private boolean isDatacenterAvailable(GreenDatacenter dc) {
        // 检查CPU利用率
        if (dc.getCpuUtilization() > 0.95) {
            return false;
        }

        // 检查队列长度
        int dcIndex = datacenters.indexOf(dc);
        if (getDatacenterQueueLength(dcIndex) > 100) {
            return false;
        }

        return true;
    }

    /**
     * 获取指定数据中心的队列长度
     */
    public int getDatacenterQueueLength(GreenDatacenter dc) {
        int index = datacenters.indexOf(dc);
        return getDatacenterQueueLength(index);
    }

    /**
     * 获取指定数据中心的队列长度
     */
    public int getDatacenterQueueLength(int datacenterIndex) {
        Queue<Cloudlet> queue = datacenterQueues.get(datacenterIndex);
        return queue != null ? queue.size() : 0;
    }

    /**
     * 从数据中心队列获取下一个任务
     */
    public Cloudlet getNextCloudletForDatacenter(int datacenterIndex) {
        Queue<Cloudlet> queue = datacenterQueues.get(datacenterIndex);
        return queue != null ? queue.poll() : null;
    }

    /**
     * 获取负载均衡度（标准差越小越均衡）
     */
    public double getLoadBalanceMetric() {
        if (datacenters.isEmpty()) {
            return 0;
        }

        // 计算每个数据中心的负载
        double[] loads = new double[datacenters.size()];
        double totalLoad = 0;

        for (int i = 0; i < datacenters.size(); i++) {
            loads[i] = datacenters.get(i).getCpuUtilization();
            totalLoad += loads[i];
        }

        double avgLoad = totalLoad / datacenters.size();

        // 计算标准差
        double variance = 0;
        for (double load : loads) {
            variance += Math.pow(load - avgLoad, 2);
        }
        variance /= datacenters.size();

        return Math.sqrt(variance);
    }

    /**
     * 获取全局风能利用率
     */
    public double getGlobalGreenEnergyRatio() {
        if (datacenters.isEmpty()) {
            return 0;
        }

        double totalGreenRatio = 0;
        for (GreenDatacenter dc : datacenters) {
            totalGreenRatio += dc.getGreenEnergyRatio();
        }

        return totalGreenRatio / datacenters.size();
    }

    /**
     * 获取任务分配统计
     */
    public Map<Integer, Integer> getAssignmentStatistics() {
        return new HashMap<>(datacenterAssignmentCount);
    }

    /**
     * 获取成功率
     */
    public double getSuccessRate() {
        return totalAssignments > 0 ? (double) successfulAssignments / totalAssignments : 0;
    }

    /**
     * 重置统计信息
     */
    public void resetStatistics() {
        totalAssignments = 0;
        successfulAssignments = 0;
        datacenterAssignmentCount.clear();
        for (int i = 0; i < datacenters.size(); i++) {
            datacenterAssignmentCount.put(i, 0);
        }
    }

    /**
     * 获取状态摘要
     */
    public String getStatusSummary() {
        StringBuilder sb = new StringBuilder();
        sb.append("全局调度状态:\n");
        sb.append(String.format("  成功率: %.2f%%\n", getSuccessRate() * 100));
        sb.append(String.format("  全局绿能比: %.2f%%\n", getGlobalGreenEnergyRatio() * 100));
        sb.append(String.format("  负载均衡度: %.3f\n", getLoadBalanceMetric()));
        sb.append("  各数据中心分配数: ").append(datacenterAssignmentCount).append("\n");
        return sb.toString();
    }

    /**
     * 处理事件（CloudSimEntity要求实现）
     */
    @Override
    public void processEvent(SimEvent event) {
        // 处理仿真事件
        LOGGER.trace("GlobalBroker处理事件: {}", event.getTag());
    }

    /**
     * 启动实体（CloudSimEntity要求实现）
     */
    @Override
    protected void startInternal() {
        LOGGER.debug("GlobalBroker started");
        // 初始化逻辑可以放在这里
    }
}
