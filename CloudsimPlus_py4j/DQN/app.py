from flask import Flask, request, jsonify
from agent import Agent
import threading
import time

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

@app.route("/store_experience", methods=["POST"])
def store_experience():
    data = request.get_json()
    global_agent.store_experience(data['state'], data['action'], data['reward'], data['nextState'])
    return "OK"

@app.route("/select_action_local", methods=["POST"])
def select_action_local():
    data = request.get_json()
    broker_id = data['broker_id']
    state = data['state']
    if isinstance(broker_id, str) and broker_id.startswith("local_"):
        broker_id = int(broker_id.replace("local_", ""))
    action = local_agents[broker_id].select_action(state)
    return str(action)

@app.route("/store_experience_local", methods=["POST"])
def store_experience_local():
    data = request.get_json()
    broker_id = data['broker_id']
    local_agents[broker_id].store_experience(data['state'], data['action'], data['reward'], data['nextState'])
    return "OK"

@app.route("/start_episode", methods=["POST"])
def start_episode():
    print("Starting new episode")
    return "OK"

@app.route("/end_episode", methods=["POST"])
def end_episode():
    print("Episode finished")
    return "OK"

# @app.route("/load_model", methods=["POST"])
# def load_model():
#     try:
#         global_agent.load("models_dqn/global_agent")
#         for i, agent in enumerate(local_agents):
#             agent.load(f"models_dqn/local_agent_{i}")
#         return jsonify({"status": "Model loaded successfully"}), 200
#     except Exception as e:
#         return jsonify({"error": str(e)}), 500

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

# training_lock = threading.Lock()
# is_training = False
#
# @app.route("/trigger_train", methods=["POST"])
# def trigger_train():
#     global is_training
#     with training_lock:
#         if not is_training:
#             is_training = True
#             threading.Thread(target=background_train).start()
#             return jsonify({"status": "Training started"}), 200
#         return jsonify({"warning": "Training is already running"}), 200


# def background_train():
#     global is_training
#     try:
#         while True:
#             with training_lock:
#                 global_agent.learn()
#                 for agent in local_agents:
#                     agent.learn()
#
#                 global_agent.save("models_dqn/global_agent")
#                 for i, agent in enumerate(local_agents):
#                     agent.save(f"models_dqn/local_agent_{i}")
#
#             time.sleep(2)
#     finally:
#         is_training = False

def background_train():
    while True:
        global_agent.learn()
        for agent in local_agents:
            agent.learn()
        time.sleep(2)
        global_agent.save("../models_dqn/global_agent")
        for i, agent in enumerate(local_agents):
            agent.save(f"../models_dqn/local_agent_{i}")

threading.Thread(target=background_train, daemon=True).start()

if __name__ == "__main__":
    app.run(port=5000)
