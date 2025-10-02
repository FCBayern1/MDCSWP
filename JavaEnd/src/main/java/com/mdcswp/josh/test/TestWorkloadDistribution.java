package com.mdcswp.josh.test;

import com.mdcswp.josh.datacenters.GreenDatacenterSimple;
import com.mdcswp.josh.utils.WorkloadFileReader;
import org.cloudsimplus.brokers.DatacenterBrokerSimple;
import org.cloudsimplus.builders.tables.CloudletsTableBuilder;
import org.cloudsimplus.cloudlets.Cloudlet;
import org.cloudsimplus.core.CloudSimPlus;
import org.cloudsimplus.datacenters.Datacenter;
import org.cloudsimplus.hosts.Host;
import org.cloudsimplus.hosts.HostSimple;
import org.cloudsimplus.resources.Pe;
import org.cloudsimplus.resources.PeSimple;
import org.cloudsimplus.schedulers.cloudlet.CloudletSchedulerSpaceShared;
import org.cloudsimplus.schedulers.cloudlet.CloudletSchedulerTimeShared;
import org.cloudsimplus.schedulers.vm.VmSchedulerTimeShared;
import org.cloudsimplus.vms.Vm;
import org.cloudsimplus.vms.VmSimple;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.*;
import java.util.stream.Collectors;

/**
 * 测试LLNL工作负载在多数据中心的分布
 * 简化版本：专注于负载分布，不考虑能耗和时间缩放
 */
public class TestWorkloadDistribution {
    private static final Logger LOGGER = LoggerFactory.getLogger(TestWorkloadDistribution.class);

    // 数据中心配置
    private static final int DATACENTER_COUNT = 10;      // 数据中心数量（对应10个turbines）
    private static final int HOSTS_PER_DC = 10;         // 每个DC的主机数
    private static final int HOST_PES = 8;              // 每台主机的PE数
    private static final int HOST_MIPS = 10000;         // 每个PE的MIPS
    private static final int HOST_RAM = 32*1024;        // 主机内存(MB)
    private static final int HOST_BW = 10000;           // 带宽
    private static final int HOST_STORAGE = 1000000;    // 存储

    // VM配置
    private static final int VMS_PER_DC = 10;           // 每个DC的VM数
    private static final int VM_PES = 4;                // 每个VM的PE数
    private static final int VM_MIPS = 2500;            // VM的MIPS
    private static final int VM_RAM = 4096;             // VM内存
    private static final int VM_BW = 1000;              // VM带宽
    private static final int VM_SIZE = 10000;           // VM存储

    // 任务配置
    private static final int MAX_CLOUDLETS = 500;        // 最大任务数（减少以加快测试）

    private CloudSimPlus simulation;
    private List<Datacenter> datacenters;
    private List<DatacenterBrokerSimple> brokers;  // 每个数据中心一个broker
    private Map<Integer, List<Vm>> datacenterVms;
    private List<Cloudlet> allCloudlets;

    public static void main(String[] args) {
        new TestWorkloadDistribution().start();
    }

    private void start() {
        LOGGER.info("========================================");
        LOGGER.info("LLNL工作负载多数据中心分布测试");
        LOGGER.info("========================================\n");

        // 初始化仿真
        initSimulation();

        // 加载工作负载并分配到不同数据中心
        loadAndDistributeWorkload();

        // 运行仿真
        runSimulation();

        // 显示结果
        showResults();
    }

    /**
     * 初始化仿真环境
     */
    private void initSimulation() {
        LOGGER.info("初始化仿真环境...");

        simulation = new CloudSimPlus();
        datacenters = new ArrayList<>();
        brokers = new ArrayList<>();
        datacenterVms = new HashMap<>();

        // 先创建所有的Simulation对象，每个数据中心使用独立的Simulation
        // 但这里我们使用单一Simulation，通过broker分离

        // 创建数据中心和broker
        for (int i = 0; i < DATACENTER_COUNT; i++) {
            // 创建数据中心
            Datacenter dc = createDatacenter(i);
            datacenters.add(dc);

            // 创建对应的broker
            DatacenterBrokerSimple broker = new DatacenterBrokerSimple(simulation);
            broker.setName("Broker-DC-" + i);
            brokers.add(broker);

            // 创建该数据中心的VMs
            List<Vm> vms = createVmsForDatacenter(i);
            datacenterVms.put(i, vms);
            broker.submitVmList(vms);

            LOGGER.info("  数据中心 DC-{}: {} 台主机, {} 个VMs", i, HOSTS_PER_DC, VMS_PER_DC);
        }

        LOGGER.info("\n创建了 {} 个数据中心，总共 {} 个VMs\n",
                   DATACENTER_COUNT, DATACENTER_COUNT * VMS_PER_DC);
    }

    /**
     * 创建数据中心
     */
    private Datacenter createDatacenter(int dcId) {
        List<Host> hostList = new ArrayList<>();

        for (int i = 0; i < HOSTS_PER_DC; i++) {
            List<Pe> peList = new ArrayList<>();
            for (int j = 0; j < HOST_PES; j++) {
                peList.add(new PeSimple(HOST_MIPS));
            }

            Host host = new HostSimple(HOST_RAM, HOST_BW, HOST_STORAGE, peList);
            host.setVmScheduler(new VmSchedulerTimeShared());
            hostList.add(host);
        }

        GreenDatacenterSimple dc = new GreenDatacenterSimple(simulation, hostList, dcId);
        dc.setName("DC-" + dcId);

        return dc;
    }

    /**
     * 为特定数据中心创建VMs
     */
    private List<Vm> createVmsForDatacenter(int dcId) {
        List<Vm> vms = new ArrayList<>();
        int baseVmId = dcId * 1000;  // 每个DC的VM ID范围不同

        for (int i = 0; i < VMS_PER_DC; i++) {
            Vm vm = new VmSimple(baseVmId + i, VM_MIPS, VM_PES);
            vm.setRam(VM_RAM)
              .setBw(VM_BW)
              .setSize(VM_SIZE)
              .setCloudletScheduler(new CloudletSchedulerSpaceShared());
            vm.setDescription("VM-DC-" + dcId);
            vms.add(vm);
        }

        return vms;
    }

    /**
     * 加载LLNL工作负载并分配到不同数据中心
     */
    private void loadAndDistributeWorkload() {
        LOGGER.info("加载LLNL工作负载...");
        
        String swfFile = "F:\\MDCSWP\\LLNL-Atlas-2006-2.1-cln.swf";
        WorkloadFileReader reader = new WorkloadFileReader();
        

        reader.setMipsPerPe(VM_MIPS);

        // 加载任务
        List<WorkloadFileReader.CloudletDescriptor> descriptors = 
            reader.loadWorkload(swfFile, MAX_CLOUDLETS);

        LOGGER.info("从LLNL文件加载了 {} 个任务\n", descriptors.size());

        // 转换为Cloudlets并分配到不同的broker
        allCloudlets = new ArrayList<>();
        
        // 使用轮询方式分配任务到不同的数据中心
        for (int i = 0; i < descriptors.size(); i++) {
            WorkloadFileReader.CloudletDescriptor desc = descriptors.get(i);
            
            // 创建Cloudlet
            Cloudlet cloudlet = desc.toCloudlet(VM_MIPS);
            
            // 限制PE数量以适应VM
            if (cloudlet.getPesNumber() > VM_PES) {
                cloudlet.setPesNumber(VM_PES);
            }
            
            // 使用轮询选择数据中心
            int dcIndex = i % DATACENTER_COUNT;
            DatacenterBrokerSimple broker = brokers.get(dcIndex);
            
            // 提交到对应的broker
            broker.submitCloudlet(cloudlet);
            allCloudlets.add(cloudlet);
        }

        // 显示分配情况
        LOGGER.info("任务分配情况:");
        for (int i = 0; i < DATACENTER_COUNT; i++) {
            int count = brokers.get(i).getCloudletWaitingList().size();
            LOGGER.info("  DC-{}: {} 个任务", i, count);
        }
        LOGGER.info("");
    }

    /**
     * 运行仿真
     */
    private void runSimulation() {
        LOGGER.info("开始仿真...");
        long startTime = System.currentTimeMillis();

        simulation.start();

        long endTime = System.currentTimeMillis();
        LOGGER.info("仿真完成！");
        LOGGER.info(String.format("  仿真时间: %.2f 秒", simulation.clock()));
        LOGGER.info("  实际耗时: {} ms\n", endTime - startTime);
    }

    /**
     * 显示结果
     */
    private void showResults() {
        LOGGER.info("========================================");
        LOGGER.info("仿真结果");
        LOGGER.info("========================================\n");

        // 统计每个数据中心的任务执行情况
        Map<String, List<Cloudlet>> dcCloudlets = new HashMap<>();
        Map<String, Integer> dcSuccessCount = new HashMap<>();
        Map<String, Double> dcAvgExecTime = new HashMap<>();

        for (DatacenterBrokerSimple broker : brokers) {
            String brokerName = broker.getName();
            List<Cloudlet> finished = broker.getCloudletFinishedList();
            dcCloudlets.put(brokerName, finished);

            // 统计成功的任务
            int successCount = (int) finished.stream()
                .filter(c -> c.getStatus() == Cloudlet.Status.SUCCESS)
                .count();
            dcSuccessCount.put(brokerName, successCount);

            // 计算平均执行时间
            if (successCount > 0) {
                double avgTime = finished.stream()
                    .filter(c -> c.getStatus() == Cloudlet.Status.SUCCESS)
                    .mapToDouble(c -> c.getFinishTime() - c.getStartTime())
                    .average()
                    .orElse(0);
                dcAvgExecTime.put(brokerName, avgTime);
            } else {
                dcAvgExecTime.put(brokerName, 0.0);
            }
        }

        // 显示每个数据中心的统计
        LOGGER.info("数据中心任务执行统计:");
        LOGGER.info("--------------------");
        
        int totalFinished = 0;
        int totalSuccess = 0;
        
        for (int i = 0; i < DATACENTER_COUNT; i++) {
            String brokerName = "Broker-DC-" + i;
            List<Cloudlet> finished = dcCloudlets.get(brokerName);
            int successCount = dcSuccessCount.get(brokerName);
            double avgTime = dcAvgExecTime.get(brokerName);
            
            totalFinished += finished.size();
            totalSuccess += successCount;
            
            LOGGER.info("DC-{}:", i);
            LOGGER.info("  完成任务: {} 个", finished.size());
            LOGGER.info("  成功任务: {} 个", successCount);
            LOGGER.info(String.format("  平均执行时间: %.2f 秒", avgTime));
            
            // 显示任务在VM上的分布
            Map<Long, Long> vmTaskCount = finished.stream()
                .collect(Collectors.groupingBy(c -> c.getVm().getId(), Collectors.counting()));
            LOGGER.info("  VM分布: {} 个VM被使用", vmTaskCount.size());
            
            if (!finished.isEmpty()) {
                // 显示该DC的前5个任务
                LOGGER.info("  前5个任务:");
                finished.stream().limit(5).forEach(c ->
                    LOGGER.info(String.format("    任务%d: VM%d, 执行时间=%.2fs",
                               c.getId(), c.getVm().getId(),
                               c.getFinishTime() - c.getStartTime())));
            }
            LOGGER.info("");
        }

        // 总体统计
        LOGGER.info("总体统计:");
        LOGGER.info("---------");
        LOGGER.info("  提交任务总数: {}", allCloudlets.size());
        LOGGER.info("  完成任务总数: {}", totalFinished);
        LOGGER.info("  成功任务总数: {}", totalSuccess);
        LOGGER.info("  总体成功率: {:.1f}%", 
                   totalFinished > 0 ? (double)totalSuccess / totalFinished * 100 : 0);

        // 资源利用率和绿色能源统计
        LOGGER.info("\n资源利用和绿色能源情况:");
        LOGGER.info("-----------------------------");

        double totalGreenGen = 0, totalGreenUse = 0, totalBrownUse = 0, totalGreenWaste = 0;

        for (int i = 0; i < DATACENTER_COUNT; i++) {
            Datacenter dc = datacenters.get(i);
            double totalMips = dc.getHostList().stream()
                .mapToDouble(Host::getTotalMipsCapacity)
                .sum();
            double usedMips = dc.getHostList().stream()
                .mapToDouble(Host::getTotalAllocatedMips)
                .sum();

            if (dc instanceof GreenDatacenterSimple) {
                GreenDatacenterSimple greenDc = (GreenDatacenterSimple) dc;
                double greenGen = greenDc.getTotalGreenGenerated() / 1000 / 3600;
                double greenUse = greenDc.getTotalGreenUsed() / 1000 / 3600;
                double brownUse = greenDc.getTotalBrownUsed() / 1000 / 3600;
                double greenWaste = greenDc.getTotalGreenWasted() / 1000 / 3600;
                double greenRatio = greenDc.getGreenEnergyRatio() * 100;

                totalGreenGen += greenGen;
                totalGreenUse += greenUse;
                totalBrownUse += brownUse;
                totalGreenWaste += greenWaste;

                LOGGER.info(String.format(
                    "DC-%d (Turbine %d): MIPS利用率=%.1f%% | " +
                    "绿能产生=%.2f kWh, 绿能使用=%.2f kWh, " +
                    "棕能使用=%.2f kWh, 绿能浪费=%.2f kWh, 绿能比例=%.1f%%",
                    i, greenDc.getTurbineId(),
                    totalMips > 0 ? usedMips / totalMips * 100 : 0,
                    greenGen, greenUse, brownUse, greenWaste, greenRatio));
            } else {
                LOGGER.info(String.format("DC-%d: MIPS容量=%.0f, 使用=%.0f, 利用率=%.1f%%",
                           i, totalMips, usedMips,
                           totalMips > 0 ? usedMips / totalMips * 100 : 0));
            }
        }

        double totalEnergy = totalGreenUse + totalBrownUse;
        LOGGER.info("\n总体绿色能源统计:");
        LOGGER.info(String.format("绿能总产生: %.2f kWh", totalGreenGen));
        LOGGER.info(String.format("绿能总使用: %.2f kWh", totalGreenUse));
        LOGGER.info(String.format("棕能总使用: %.2f kWh", totalBrownUse));
        LOGGER.info(String.format("绿能总浪费: %.2f kWh", totalGreenWaste));
        LOGGER.info(String.format("系统绿能比例: %.1f%%",
                   totalEnergy > 0 ? totalGreenUse / totalEnergy * 100 : 0));

        // 收集所有完成的任务
        List<Cloudlet> allFinished = new ArrayList<>();
        for (DatacenterBrokerSimple broker : brokers) {
            allFinished.addAll(broker.getCloudletFinishedList());
        }

        // 使用CloudSimPlus的表格构建器显示任务执行情况
        LOGGER.info("\n任务执行详情表:");
        LOGGER.info("================\n");

        // 构建并显示表格
        CloudletsTableBuilder tableBuilder = new CloudletsTableBuilder(allFinished);
        tableBuilder.build();



        // 额外显示数据中心分布信息
        LOGGER.info("\n任务在数据中心的分布详情:");
        LOGGER.info("========================");
        allFinished.stream()
            .limit(10)
            .forEach(c -> {
                String dcName = c.getVm().getHost().getDatacenter().getName();
                LOGGER.info(String.format("任务%d -> %s | VM%d | 执行时间=%.2fs",
                           c.getId(), dcName, c.getVm().getId(),
                           c.getFinishTime() - c.getStartTime()));
            });

        LOGGER.info("\n========================================");
        LOGGER.info("测试完成！");
        LOGGER.info("========================================");
    }
}