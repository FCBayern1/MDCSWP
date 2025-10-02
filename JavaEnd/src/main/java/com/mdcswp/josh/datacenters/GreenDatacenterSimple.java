package com.mdcswp.josh.datacenters;

import com.mdcswp.josh.utils.WindPowerDataLoader;
import lombok.Getter;
import lombok.Setter;
import org.cloudsimplus.core.CloudSimPlus;
import org.cloudsimplus.core.events.SimEvent;
import org.cloudsimplus.datacenters.DatacenterSimple;
import org.cloudsimplus.hosts.Host;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.Arrays;
import java.util.List;

@Getter
@Setter
public class GreenDatacenterSimple extends DatacenterSimple {
    private static final Logger LOGGER = LoggerFactory.getLogger(GreenDatacenterSimple.class);

    private static final int UPDATE_ENERGY = 1001;
    private static final double UPDATE_INTERVAL = 600.0;
    private static final double MAX_SIMULATION_TIME = 5086800.0;

    private static WindPowerDataLoader windDataLoader;
    private static final String CSV_PATH = "F:/MDCSWP/JavaEnd/src/main/java/Data/wind_power_10_turbines.csv";

    private final int turbineId;

    private double totalGreenGenerated = 0.0;
    private double totalGreenUsed = 0.0;
    private double totalBrownUsed = 0.0;
    private double totalGreenWasted = 0.0;

    private double lastUpdateTime = 0.0;
    private double currentWindPower = 0.0;

    static {
        windDataLoader = new WindPowerDataLoader();
        windDataLoader.setMaxPower(2000000);
        windDataLoader.loadFromCSV(CSV_PATH, Arrays.asList(0, 1, 2, 3, 4, 5, 6, 7, 8, 9));
    }

    public GreenDatacenterSimple(CloudSimPlus simulation, List<Host> hostList, int turbineId) {
        super(simulation, hostList);
        this.turbineId = turbineId;
        LOGGER.info("Created GreenDatacenter {} with Turbine {}", getName(), turbineId);
    }

    @Override
    protected void startInternal() {
        super.startInternal();
        schedule(this, UPDATE_INTERVAL, UPDATE_ENERGY);
        LOGGER.debug("Datacenter {} scheduled first energy update at time {}",
                    getName(), UPDATE_INTERVAL);
    }

    @Override
    public void processEvent(SimEvent evt) {
        if (evt.getTag() == UPDATE_ENERGY) {
            updateEnergy();
            double nextTime = getSimulation().clock() + UPDATE_INTERVAL;
            if (nextTime < MAX_SIMULATION_TIME) {
                schedule(this, UPDATE_INTERVAL, UPDATE_ENERGY);
            }
        }
        super.processEvent(evt);
    }

    @Override
    protected double updateHostsProcessing() {
        updateEnergy();
        return super.updateHostsProcessing();
    }

    private void updateEnergy() {
        double currentTime = getSimulation().clock();

        if (lastUpdateTime < currentTime) {
            double timeDelta = currentTime - lastUpdateTime;

            currentWindPower = getWindPowerAtTime(currentTime);
            double greenEnergyGenerated = calculateWindEnergy(lastUpdateTime, currentTime);
            totalGreenGenerated += greenEnergyGenerated;

            double totalHostsPowerW = getHostList().stream()
                .mapToDouble(Host::getTotalAllocatedMips)
                .sum() * 0.1;

            double energyRequired = totalHostsPowerW * timeDelta;

            if (greenEnergyGenerated >= energyRequired) {
                totalGreenUsed += energyRequired;
                totalGreenWasted += (greenEnergyGenerated - energyRequired);
            } else {
                totalGreenUsed += greenEnergyGenerated;
                totalBrownUsed += (energyRequired - greenEnergyGenerated);
            }

            lastUpdateTime = currentTime;
        }
    }

    private double getWindPowerAtTime(double time) {
        return windDataLoader.getPower(turbineId, (long)time);
    }

    private double calculateWindEnergy(double startTime, double endTime) {
        if (startTime >= endTime) {
            return 0.0;
        }

        double startPower = getWindPowerAtTime(startTime);
        double endPower = getWindPowerAtTime(endTime);
        double avgPower = (startPower + endPower) / 2.0;
        double duration = endTime - startTime;

        return avgPower * duration;
    }

    public double[] getPredictedWindPower(double currentTime, int horizonMinutes) {
        return windDataLoader.getFuturePowerPrediction(turbineId, (long)currentTime, horizonMinutes * 60L, horizonMinutes / 10);
    }


    public double getGreenEnergyRatio() {
        double totalUsed = totalGreenUsed + totalBrownUsed;
        return totalUsed > 0 ? totalGreenUsed / totalUsed : 0.0;
    }
}
