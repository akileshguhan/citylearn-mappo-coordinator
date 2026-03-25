import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from citylearn.citylearn import CityLearnEnv
from mappo_agent import MAPPOAgent
from coordinator import Coordinator

SCHEMA    = "citylearn_challenge_2022_phase_1"
COORD_DIM = 2
DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Set True to enable LLM during evaluation (requires ANTHROPIC_API_KEY)
USE_LLM   = False


def load_agents(n_agents, raw_obs_dim, global_obs_dim, coord_dim, path_template):
    agents = []
    for i in range(n_agents):
        agent = MAPPOAgent(
            agent_id       = i,
            obs_dim        = raw_obs_dim,
            global_obs_dim = global_obs_dim,
            coord_dim      = coord_dim,
            device         = str(DEVICE),
        )
        agent.load(path_template.format(i))
        agents.append(agent)
    return agents


def run_mappo_coord(env, agents, coordinator):
    obs_list = env.reset()
    if isinstance(obs_list, tuple):
        obs_list = obs_list[0]
    coordinator.reset()

    n_agents   = len(agents)
    done       = False
    total      = 0.0
    soc_log    = [[] for _ in range(n_agents)]
    reward_log = []
    slot_log   = []

    while not done:
        coord_signal = coordinator.get_coordination_signal(env, obs_list)
        slot_log.append([int(coord_signal[i, 0]) for i in range(n_agents)])

        aug_obs_list = [
            np.concatenate([np.array(obs_list[i], dtype=np.float32),
                            coord_signal[i]])
            for i in range(n_agents)
        ]
        global_obs = np.concatenate(aug_obs_list)

        actions = []
        for i, agent in enumerate(agents):
            action, _ = agent.select_action(aug_obs_list[i], deterministic=True)
            actions.append(action)

        cl_actions = [[float(a)] for a in actions]
        next_obs_list, rewards, done, truncated, info = env.step(cl_actions)

        team_reward  = float(np.mean(rewards))
        total       += team_reward
        reward_log.append(team_reward)

        for i, building in enumerate(env.buildings):
            try:
                soc_arr = building.electrical_storage.soc
                nonzero = soc_arr[soc_arr > 0]
                soc_val = float(nonzero[-1]) if len(nonzero) > 0 else 0.0
                soc_log[i].append(soc_val)
            except:
                soc_log[i].append(0.5)

        obs_list = next_obs_list

    return total, soc_log, reward_log, slot_log


def run_rbc(env):
    obs_list = env.reset()
    if isinstance(obs_list, tuple):
        obs_list = obs_list[0]
    done  = False
    total = 0.0
    step  = 0
    while not done:
        hour    = step % 24
        action  = 0.5 if 10 <= hour <= 15 else (-0.5 if 18 <= hour <= 22 else 0.0)
        actions = [[action] for _ in range(len(env.buildings))]
        obs_list, rewards, done, truncated, info = env.step(actions)
        total += float(np.mean(rewards))
        step  += 1
    return total


def evaluate():
    print("=" * 60)
    print("  MAPPO + Coordinator — Evaluation")
    print("=" * 60)

    env      = CityLearnEnv(schema=SCHEMA)
    obs_list = env.reset()
    if isinstance(obs_list, tuple):
        obs_list = obs_list[0]

    n_agents       = len(env.buildings)
    raw_obs_dim    = len(obs_list[0])
    aug_obs_dim    = raw_obs_dim + COORD_DIM
    global_obs_dim = aug_obs_dim * n_agents

    coordinator = Coordinator(n_agents=n_agents, use_llm=USE_LLM)
    agents      = load_agents(n_agents, raw_obs_dim, global_obs_dim,
                              COORD_DIM, "mappo_coord_checkpoints/agent_{}_final.pt")

    print("Running RBC baseline...")
    rbc_reward = run_rbc(env)
    print(f"  RBC: {rbc_reward:.2f}")

    print("Running MAPPO + Coordinator...")
    mappo_reward, soc_log, reward_log, slot_log = run_mappo_coord(
        env, agents, coordinator)
    print(f"  MAPPO + Coord: {mappo_reward:.2f}")

    delta = (mappo_reward - rbc_reward) / abs(rbc_reward) * 100
    print(f"\n  Improvement vs RBC: {delta:+.1f}%")
    print(f"  Total LLM calls   : {coordinator.llm_calls}")
    print("=" * 60)

    # ---- Plot 1: SoC — first 7 days ----
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    fig.suptitle("MAPPO + Coordinator — Evaluation", fontsize=13, fontweight="bold")

    ax   = axes[0]
    T    = min(168, len(soc_log[0]))
    cols = ["steelblue", "darkorange", "green", "crimson", "purple"]
    for i in range(n_agents):
        ax.plot(range(T), soc_log[i][:T], color=cols[i],
                alpha=0.8, label=f"B{i+1}")
    ax.axhline(0.2, ls="--", color="red",  alpha=0.4, label="Min SoC")
    ax.axhline(0.8, ls="--", color="blue", alpha=0.4, label="Max SoC")
    ax.set_title("Battery SoC — First 7 Days")
    ax.set_xlabel("Hour")
    ax.set_ylabel("State of Charge")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # ---- Plot 2: Coordinator slots — first 7 days ----
    ax       = axes[1]
    slot_arr = np.array(slot_log[:T])   # (T, n_agents)
    for i in range(n_agents):
        ax.plot(range(T), slot_arr[:, i] + i * 0.05,
                color=cols[i], alpha=0.7, label=f"B{i+1}", lw=1)
    ax.set_yticks([-1, 0, 1])
    ax.set_yticklabels(["Discharge", "Hold", "Charge"])
    ax.set_title("Coordinator Slot Assignments — First 7 Days")
    ax.set_xlabel("Hour")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("mappo_coord_evaluation.png", dpi=150)
    print("Saved: mappo_coord_evaluation.png")

    # ---- Plot 3: Step rewards ----
    plt.figure(figsize=(12, 4))
    plt.plot(reward_log, color="darkorange", alpha=0.6, lw=1)
    plt.title("MAPPO + Coordinator — Step Reward")
    plt.xlabel("Timestep (hours)")
    plt.ylabel("Team Reward")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("mappo_coord_step_rewards.png", dpi=150)
    print("Saved: mappo_coord_step_rewards.png")


if __name__ == "__main__":
    evaluate()
