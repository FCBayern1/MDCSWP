package com.mdcswp.josh.test;

import com.mdcswp.josh.brokers.GlobalBrokerRoundRobin;
import com.mdcswp.josh.datacenters.GreenDatacenterSimple;
import com.mdcswp.josh.utils.WorkloadFileReader;
import org.cloudsimplus.brokers.DatacenterBrokerSimple;
import org.cloudsimplus.builders.tables.CloudletsTableBuilder;
import org.cloudsimplus.cloudlets.Cloudlet;
import org.cloudsimplus.core.CloudSimPlus;
import org.cloudsimplus.datacenters.Datacenter;
import org.cloudsimplus.hosts.Host;
import org.cloudsimplus.hosts.HostSimple;
import org.cloudsimplus.power.models.PowerModelHostSimple;
import org.cloudsimplus.resources.Pe;
import org.cloudsimplus.resources.PeSimple;
import org.cloudsimplus.schedulers.cloudlet.CloudletSchedulerSpaceShared;
import org.cloudsimplus.schedulers.vm.VmSchedulerTimeShared;
import org.cloudsimplus.vms.Vm;
import org.cloudsimplus.vms.VmSimple;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public class TestGreenDatacenter {
    private static final Logger LOGGER = LoggerFactory.getLogger(TestGreenDatacenter.class);

    private static final int DATACENTER_COUNT = 10;
    private static final int HOSTS_PER_DC = 25;
    private static final int VMS_PER_DC = 50;
    private static final int MAX_CLOUDLETS = 50;

    private static final int[] H_PES = {56, 128, 48, 64, 16, 12};
    private static final int[] H_MIPS = {604800, 627200, 587520, 332800, 187712, 146880};
    private static final long[] H_RAM = {64*1024, 256*1024, 64*1024, 64*1024, 48*1024, 64*1024};
    private static final long H_BW = 10000;
    private static final long H_STORAGE = 1000000;

    private static final double[][] H_POWER = {
        {50.0, 432.0},
        {94.6, 408.0},
        {227.0, 895.0},
        {110.0, 446.0},
        {116.0, 475.0},
        {62.0, 228.0}
    };

    private static final int VM_PES = 4;
    private static final int VM_MIPS = 10000;
    private static final int VM_RAM = 4096;
    private static final int VM_BW = 1000;
    private static final int VM_SIZE = 10000;

    private CloudSimPlus simulation;
    private List<Datacenter> datacenters;
    private GlobalBrokerRoundRobin globalBroker;
    private List<DatacenterBrokerSimple> localBrokers;
    private Map<Integer, List<Vm>> dcVmMap;
    private List<Cloudlet> cloudletList;

    public static void main(String[] args) {
        new TestGreenDatacenter().start();
    }

    private void start() {
        LOGGER.info("========================================");
        LOGGER.info("Round Robin");
        LOGGER.info("========================================\n");

        initSimulation();
        loadWorkload();
        runSimulation();
        showResults();
    }

    private void initSimulation() {
        LOGGER.info("初始化仿真环境...");

        simulation = new CloudSimPlus();
        datacenters = new ArrayList<>();
        localBrokers = new ArrayList<>();
        dcVmMap = new HashMap<>();

        for (int i = 0; i < DATACENTER_COUNT; i++) {
            Datacenter dc = createDatacenter(i);
            datacenters.add(dc);

            DatacenterBrokerSimple broker = new DatacenterBrokerSimple(simulation);
            broker.setName("LocalBroker-DC-" + i);
            localBrokers.add(broker);

            List<Vm> vms = createVmsForDatacenter(i);
            dcVmMap.put(i, vms);
            broker.submitVmList(vms);

            LOGGER.info("  数据中心 DC-{}: 25个混合配置主机, {} VMs, Turbine {}", i, vms.size(), i);
        }

        globalBroker = new GlobalBrokerRoundRobin(datacenters);

        LOGGER.info("\n创建了 {} 个数据中心，总共 {} 个VMs\n", DATACENTER_COUNT, DATACENTER_COUNT * VMS_PER_DC);
    }

    private Datacenter createDatacenter(int dcId) {
        List<Host> hostList = new ArrayList<>();

        for (int i = 0; i < HOSTS_PER_DC; i++) {
            int hostType = i % H_PES.length;

            List<Pe> peList = new ArrayList<>();
            int pesPerCore = H_MIPS[hostType] / H_PES[hostType];
            for (int j = 0; j < H_PES[hostType]; j++) {
                peList.add(new PeSimple(pesPerCore));
            }

            Host host = new HostSimple(H_RAM[hostType], H_BW, H_STORAGE, peList);
            host.setVmScheduler(new VmSchedulerTimeShared());
            LOGGER.info("Creating host {} with type {}: static={}, max={}", i, hostType, H_POWER[hostType][0], H_POWER[hostType][1]);


            hostList.add(host);
        }

        GreenDatacenterSimple dc = new GreenDatacenterSimple(simulation, hostList, dcId);
        dc.setName("DC-" + dcId);

        return dc;
    }

    private List<Vm> createVmsForDatacenter(int dcId) {
        List<Vm> vms = new ArrayList<>();
        int baseVmId = dcId * 1000;

        for (int i = 0; i < VMS_PER_DC; i++) {
            Vm vm = new VmSimple(baseVmId + i, VM_MIPS, VM_PES);
            vm.setRam(VM_RAM).setBw(VM_BW).setSize(VM_SIZE)
                .setCloudletScheduler(new CloudletSchedulerSpaceShared());
            vms.add(vm);
        }

        return vms;
    }

    private void loadWorkload() {
        LOGGER.info("加载LLNL工作负载...");

        String swfFile = "F:\\MDCSWP\\LLNL-Atlas-2006-2.1-cln.swf";
        WorkloadFileReader reader = new WorkloadFileReader();
        reader.setMipsPerPe(VM_MIPS);

        List<WorkloadFileReader.CloudletDescriptor> descriptors =
            reader.loadWorkload(swfFile, MAX_CLOUDLETS);

        LOGGER.info("从LLNL文件加载了 {} 个任务\n", descriptors.size());

        cloudletList = new ArrayList<>();
        for (int i = 0; i < descriptors.size(); i++) {
            WorkloadFileReader.CloudletDescriptor desc = descriptors.get(i);
            Cloudlet cloudlet = desc.toCloudlet(VM_MIPS);

            if (cloudlet.getPesNumber() > VM_PES) {
                cloudlet.setPesNumber(VM_PES);
            }

            int dcIndex = globalBroker.selectDatacenter(cloudlet);
            DatacenterBrokerSimple broker = localBrokers.get(dcIndex);
            broker.submitCloudlet(cloudlet);

            cloudletList.add(cloudlet);
        }

        LOGGER.info("使用Global Broker (Round Robin) 分配了 {} 个任务到 {} 个数据中心\n",
                   cloudletList.size(), DATACENTER_COUNT);
    }

    private void runSimulation() {
        LOGGER.info("开始仿真...");
        long startTime = System.currentTimeMillis();

        simulation.start();

        long endTime = System.currentTimeMillis();
        LOGGER.info("仿真完成！");
        LOGGER.info(String.format("  仿真时间: %.2f 秒", simulation.clock()));
        LOGGER.info("  实际耗时: {} ms\n", endTime - startTime);
    }

    private void showResults() {
        LOGGER.info("========================================");
        LOGGER.info("仿真结果");
        LOGGER.info("========================================\n");

        List<Cloudlet> allFinished = new ArrayList<>();
        for (DatacenterBrokerSimple broker : localBrokers) {
            allFinished.addAll(broker.getCloudletFinishedList());
        }

        int successCount = (int) allFinished.stream()
            .filter(c -> c.getStatus() == Cloudlet.Status.SUCCESS)
            .count();

        LOGGER.info("任务执行统计:");
        LOGGER.info("  提交任务: {}", cloudletList.size());
        LOGGER.info("  完成任务: {}", allFinished.size());
        LOGGER.info("  成功任务: {}", successCount);
        LOGGER.info(String.format("  成功率: %.1f%%\n",
            allFinished.size() > 0 ? (double)successCount / allFinished.size() * 100 : 0));

        LOGGER.info("绿色能源统计:");
        LOGGER.info("-----------------------------");

        double totalGreenGen = 0, totalGreenUse = 0, totalBrownUse = 0, totalGreenWaste = 0;

        for (int i = 0; i < DATACENTER_COUNT; i++) {
            Datacenter dc = datacenters.get(i);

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

                long taskCount = allFinished.stream()
                    .filter(c -> c.getVm().getHost().getDatacenter().equals(dc))
                    .count();

                LOGGER.info(String.format(
                    "DC-%d (Turbine %d): 任务=%d | " +
                    "绿能产生=%.2f kWh, 绿能使用=%.2f kWh, " +
                    "棕能使用=%.2f kWh, 绿能浪费=%.2f kWh, 绿能比例=%.1f%%",
                    i, greenDc.getTurbineId(), taskCount,
                    greenGen, greenUse, brownUse, greenWaste, greenRatio));
            }
        }

        double totalEnergy = totalGreenUse + totalBrownUse;
        LOGGER.info("\n总体绿色能源统计:");
        LOGGER.info(String.format("绿能总产生: %.2f kWh", totalGreenGen));
        LOGGER.info(String.format("绿能总使用: %.2f kWh", totalGreenUse));
        LOGGER.info(String.format("棕能总使用: %.2f kWh", totalBrownUse));
        LOGGER.info(String.format("绿能总浪费: %.2f kWh", totalGreenWaste));
        LOGGER.info(String.format("系统绿能比例: %.1f%%\n",
            totalEnergy > 0 ? totalGreenUse / totalEnergy * 100 : 0));

        LOGGER.info("任务执行详情表:");
        LOGGER.info("================\n");
        new CloudletsTableBuilder(allFinished).build();

        LOGGER.info("\n任务分布到数据中心的统计:");
        LOGGER.info("========================");
        for (int i = 0; i < DATACENTER_COUNT; i++) {
            Datacenter dc = datacenters.get(i);
            long count = allFinished.stream()
                .filter(c -> c.getVm().getHost().getDatacenter().equals(dc))
                .count();
            LOGGER.info("DC-{}: {} 个任务", i, count);
        }

        LOGGER.info("\n========================================");
        LOGGER.info("测试完成！");
        LOGGER.info("========================================");
    }
}