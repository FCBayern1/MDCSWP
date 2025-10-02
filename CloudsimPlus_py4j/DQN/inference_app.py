from flask import Flask, request, jsonify
from agent import Agent

app = Flask(__name__)
DC_NUM = 10
HOSTS = 4

global_agent = Agent(state_dim=(DC_NUM*5 + 3), action_dim=DC_NUM)
local_agents = [Agent(state_dim=(HOSTS*3 + 3), action_dim=HOSTS) for _ in range(DC_NUM)]

@app.route("/select_action", methods=["POST"])
def select_action():
    state = request.get_json()
    action = global_agent.select_action(state)
    return str(action)

@app.route("/select_action_local", methods=["POST"])
def select_action_local():
    data = request.get_json()
    broker_id = data['broker_id']
    state = data['state']
    if isinstance(broker_id, str) and broker_id.startswith("local_"):
        broker_id = int(broker_id.replace("local_", ""))
    action = local_agents[broker_id].select_action(state)
    return str(action)

@app.route("/load_model", methods=["POST"])
def load_model():
    try:
        data = request.get_json()
        agent_id = data.get("agent_id", "")

        if agent_id == "global":
            global_agent.load("models_dqn/global_agent")
            return jsonify({"status": "Global agent loaded successfully"}), 200

        elif agent_id.startswith("local_"):
            index = int(agent_id.replace("local_", ""))
            if 0 <= index < len(local_agents):
                local_agents[index].load(f"models_dqn/local_agent_{index}")
                return jsonify({"status": f"Local agent {index} loaded successfully"}), 200
            else:
                return jsonify({"error": "Invalid local agent index"}), 400

        else:
            return jsonify({"error": "Invalid agent_id"}), 400

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(port=5000)