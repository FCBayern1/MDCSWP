from py4j.java_gateway import JavaGateway
gateway = JavaGateway()

result = gateway.entry_point.addition(3, 5)
print(result)
