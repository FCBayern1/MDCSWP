import json

from flask import Flask, request, jsonify
from ppo_agent import PPOAgent
import threading
import time
import torch

app = Flask(__name__)

DC_NUM = 10
HOSTS = 4
STATE_DIM_GLOBAL = DC_NUM * 5 + 3
STATE_DIM_LOCAL = HOSTS * 3 + 3
ACTION_DIM_GLOBAL = DC_NUM
ACTION_DIM_LOCAL = HOSTS
EPISODE_COUNTER = 0
EPISODE_LIMIT = 20

# Initialise PPO agent
global_agent = PPOAgent(name = "global_agent",state_dim=STATE_DIM_GLOBAL, action_dim=ACTION_DIM_GLOBAL)
local_agents = [PPOAgent(name = f"local_agent_{n}", state_dim=STATE_DIM_LOCAL, action_dim=ACTION_DIM_LOCAL) for n in range(DC_NUM)]

try:
    global_agent.load("models_ppo/global_agent")
    print("✅ Loaded global agent model on startup.")
    for i, agent in enumerate(local_agents):
        agent.load(f"models_ppo/local_agent_{i}")
        print(f"✅ Loaded local agent {i} model on startup.")
except Exception as e:
    print(f"⚠️ No saved model found or load failed: {e}")


# === Action Interface ===
@app.route("/select_action", methods=["POST"])
def select_action():
    state = request.get_json()
    action, log_prob, value = global_agent.select_action(state)
    return jsonify({
        "action": action,
        "log_prob": log_prob,
        "value": value
    })

@app.route("/select_action_local", methods=["POST"])
def select_action_local():
    data = request.get_json()
    broker_id = int(str(data['broker_id']).replace("local_", ""))
    state = data['state']
    action, log_prob, value = local_agents[broker_id].select_action(state)
    return jsonify({
        "action": action,
        "log_prob": log_prob,
        "value": value
    })
# === Experience Store Interface ===
@app.route("/store_experience", methods=["POST"])
def store_experience():
    data = request.get_json()
    global_agent.store_transition(data['state'], data['action'], data['reward'], data['nextState'], data['done'], data['log_prob'],data['value'])
    return "OK"

@app.route("/store_experience_local", methods=["POST"])
def store_experience_local():
    data = request.get_json()
    broker_id = int(str(data['broker_id']).replace("local_", ""))
    local_agents[broker_id].store_transition(data['state'], data['action'], data['reward'], data['nextState'], data['done'], data['log_prob'], data['value'])
    return "OK"

# === Episode Control ===
@app.route("/start_episode", methods=["POST"])
def start_episode():
    print("New episode started.")
    return "OK"

@app.route("/end_episode", methods=["POST"])
def end_episode():
    global EPISODE_COUNTER
    EPISODE_COUNTER += 1
    print(f"Episode {EPISODE_COUNTER} ended.")

    with open("episode_counter.txt", "w") as f:
        f.write(str(EPISODE_COUNTER))

    if EPISODE_COUNTER >= EPISODE_LIMIT:
        print("All episodes finished. Plotting loss curve...")
        global_agent.plot_training_curve()

    return "OK"
# === model load interface ===
@app.route("/load_model", methods=["POST"])
def load_model():
    try:
        global_agent.load("models_ppo/global_agent")
        for i, agent in enumerate(local_agents):
            agent.load(f"models_ppo/local_agent_{i}")
        return jsonify({"status": "Model loaded"}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# === Background training ===
# def background_training():
#     while True:
#         global_agent.learn()
#         global_agent.save("models_ppo/global_agent")
#         for i, agent in enumerate(local_agents):
#             agent.learn()
#             agent.save(f"models_ppo/local_agent_{i}")
#         time.sleep(5)

# threading.Thread(target=background_training, daemon=True).start()

@app.route("/log_episode_metrics", methods=["POST"])
def log_episode_metrics():
    data = request.get_json()
    print(f"Episode {data['episode']}: GreenUsed = {data['greenUsed']}, greenRatio = {data['greenRatio']:.2f}%, Ratio = {data['ratio']:.2f}%, totalReward = {data['totalReward']}, TotalGreenResource = {data['totalGreenEnergyResource']}, TotalSurplus = {data['totalSurplus']}, Makespan = {data['makespan']}")
    with open("episode_metrics_log.jsonl", "a") as f:
        f.write(json.dumps(data) + "\n")
    return "OK"

@app.route("/clear_log", methods=["POST"])
def clear_log():
    with open("episode_metrics_log.jsonl", "w") as f:
        f.truncate(0)
    print("Log file cleared")
    return "OK"


# @app.route("/trigger_train", methods=["POST"])
# def trigger_train():
#     print("Triggering training...")
#     try:
#         global_agent.learn()
#         global_agent.save("models_ppo/global_agent")
#         for i, agent in enumerate(local_agents):
#             agent.learn()
#             agent.save(f"models_ppo/local_agent_{i}")
#         return "Training done", 200
#     except Exception as e:
#         print(f"Error in training: {e}")
#         return "Training failed", 500

if __name__ == "__main__":
    app.run(port=5000)
