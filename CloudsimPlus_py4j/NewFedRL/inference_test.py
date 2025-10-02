from IPython.testing.plugin.pytest_ipdoctest import DOCTEST_REPORT_CHOICE_UDIFF
from flask import Flask, request, jsonify
from new_ppo_agent import PPOAgent

app = Flask(__name__)

DC_NUM = 10
HOSTS = 25
STATE_DIM_GLOBAL = DC_NUM * 5 + 2 + 2
STATE_DIM_LOCAL = HOSTS * 7 + 4 + 2
ACTION_DIM_GLOBAL = DC_NUM
ACTION_DIM_LOCAL = HOSTS

global_agent = PPOAgent(name = "Global_Agent", state_dim = STATE_DIM_GLOBAL, action_dim = ACTION_DIM_GLOBAL)
local_agents = [PPOAgent(name = f"Local_Agent_{n}", state_dim = STATE_DIM_LOCAL, action_dim = ACTION_DIM_LOCAL) for n in range(DC_NUM)]

try:
    global_agent.load("/Users/joshua/CloudsimPlus_py4j/NewFedRL/model_ppo_fedprox_dp_secure/global_agent_final")
    print("Loaded global agent model on startup.")
    for i, agent in enumerate(local_agents):
        agent.load(f"/Users/joshua/CloudsimPlus_py4j/NewFedRL/model_ppo_fedprox_dp_secure/local_agent_{i}_final")
except Exception as e:
    print(f" No save model found or load failed: {e}")

@app.route("/select_action", methods=["POST"])
def select_action():
    state = request.get_json()
    if len(state) != STATE_DIM_GLOBAL:
        print(f"WARNING: Expected state dim {STATE_DIM_GLOBAL}, got {len(state)}")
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

    if len(state) != STATE_DIM_LOCAL:
        print(f"WARNING: Local state dim expected {STATE_DIM_LOCAL}, got {len(state)}")

    action, log_prob, value = local_agents[broker_id].select_action(state)
    return jsonify({
        "action": action,
        "log_prob": log_prob,
        "value": value
    })


# inference_test.py
@app.route("/store_experience", methods=["POST"])
def store_experience():
    return "OK"

@app.route("/store_experience_local", methods=["POST"])
def store_experience_local():
    return "OK"

if __name__ == "__main__":
    app.run(port=5000, debug=False)