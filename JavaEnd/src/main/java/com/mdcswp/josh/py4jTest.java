package com.mdcswp.josh;
import py4j.GatewayServer;
public class py4jTest {
    public int addition(int first, int second) {
        return first + second;
    }
    public static void main(String[] args) {
        py4jTest app = new py4jTest();
        GatewayServer server = new GatewayServer(app);
        server.start();
        System.out.println("Gateway Server Started");
    }
}
