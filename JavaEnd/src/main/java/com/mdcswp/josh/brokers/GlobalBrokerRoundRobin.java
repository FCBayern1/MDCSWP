package com.mdcswp.josh.brokers;

import org.cloudsimplus.cloudlets.Cloudlet;
import org.cloudsimplus.datacenters.Datacenter;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.List;

public class GlobalBrokerRoundRobin {
    private static final Logger LOGGER = LoggerFactory.getLogger(GlobalBrokerRoundRobin.class);

    private final List<Datacenter> datacenters;
    private int currentDcIndex = 0;

    public GlobalBrokerRoundRobin(List<Datacenter> datacenters) {
        this.datacenters = datacenters;
    }

    public int selectDatacenter(Cloudlet cloudlet) {
        int selected = currentDcIndex;
        currentDcIndex = (currentDcIndex + 1) % datacenters.size();

        LOGGER.debug("Cloudlet {} assigned to DC-{}", cloudlet.getId(), selected);
        return selected;
    }

    public Datacenter getDatacenter(int index) {
        return datacenters.get(index);
    }

    public int getDatacenterCount() {
        return datacenters.size();
    }
}