import json

from flask import Flask, request, jsonify
from new_ppo_agent import PPOAgent
import threading
import time
import torch

app = Flask(__name__)

DC_NUM = 10
HOSTS = 4
STATE_DIM_GLOBAL = DC_NUM * 5 + 3
STATE_DIM_LOCAL = HOSTS * 4 + 3
ACTION_DIM_GLOBAL = DC_NUM
ACTION_DIM_LOCAL = HOSTS

global_agent = PPOAgent(name = "global_agent",state_dim=STATE_DIM_GLOBAL, action_dim=ACTION_DIM_GLOBAL)
local_agents = [PPOAgent(name = f"local_agent_{n}", state_dim=STATE_DIM_LOCAL, action_dim=ACTION_DIM_LOCAL) for n in range(DC_NUM)]

try:
    global_agent.load("/Users/joshua/CloudsimPlus_DQN/PPO_LR/models_ppo/global_agent")
    print("✅ Loaded global agent model on startup.")
    for i, agent in enumerate(local_agents):
        agent.load(f"/Users/joshua/CloudsimPlus_DQN/PPO_LR/models_ppo/local_agent_{i}")
        print(f"✅ Loaded local agent {i} model on startup.")
except Exception as e:
    print(f" No saved model found or load failed: {e}")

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

if __name__ == "__main__":
    app.run(port=5000)

