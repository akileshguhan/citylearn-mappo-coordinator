import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from citylearn.citylearn import CityLearnEnv
from mappo_agent import MAPPOAgent
from coordinator import Coordinator

# ---- Only this changes ----
SCHEMA    = "citylearn_challenge_2022_phase_2"
# ---------------------------

COORD_DIM = 2
DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

        cl_actions        = [[float(a)] for a in actions]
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


def evaluate_transfer():
    print("=" * 60)
    print(f"  Transfer Evaluation on: {SCHEMA}")
    print("=" * 60)

    env      = CityLearnEnv(schema=SCHEMA)
    obs_list = env.reset()
    if isinstance(obs_list, tuple):
        obs_list = obs_list[0]

    n_agents       = len(env.buildings)
    raw_obs_dim    = len(obs_list[0])
    aug_obs_dim    = raw_obs_dim + COORD_DIM
    global_obs_dim = aug_obs_dim * n_agents

    print(f"Buildings : {n_agents}")
    print(f"Obs dim   : {raw_obs_dim}  (must be 28 to be compatible)")

    if raw_obs_dim != 28:
        print("ERROR: obs_dim mismatch — agents trained on 28 features, "
              f"this schema has {raw_obs_dim}. Cannot transfer.")
        return

    coordinator = Coordinator(n_agents=n_agents, use_llm=USE_LLM)
    agents      = load_agents(n_agents, raw_obs_dim, global_obs_dim,
                              COORD_DIM, "mappo_coord_checkpoints/agent_{}_final.pt")

    print("\nRunning RBC baseline on Phase 2...")
    rbc_reward = run_rbc(env)
    print(f"  RBC: {rbc_reward:.2f}")

    print("Running MAPPO + Coordinator on Phase 2...")
    mappo_reward, soc_log, reward_log, slot_log = run_mappo_coord(
        env, agents, coordinator)
    print(f"  MAPPO + Coord: {mappo_reward:.2f}")

    delta = (mappo_reward - rbc_reward) / abs(rbc_reward) * 100
    print(f"\n  Improvement vs RBC : {delta:+.1f}%")
    print("=" * 60)

    # ---- Comparison bar chart ----
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    fig.suptitle(f"Transfer Evaluation — {SCHEMA}", fontsize=13, fontweight="bold")

    ax = axes[0]
    bars = ax.bar(["RBC", "MAPPO+Coord"],
                  [rbc_reward, mappo_reward],
                  color=["gray", "steelblue"], alpha=0.85, edgecolor="black")
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() - abs(bar.get_height()) * 0.03,
                f"{bar.get_height():.0f}",
                ha="center", va="top", fontsize=11, color="white", fontweight="bold")
    ax.set_title("Total Episode Reward")
    ax.set_ylabel("Reward (higher = better)")
    ax.grid(True, alpha=0.3, axis="y")

    # ---- SoC plot ----
    ax   = axes[1]
    T    = min(168, len(soc_log[0]))
    cols = ["steelblue", "darkorange", "green", "crimson", "purple"]
    for i in range(n_agents):
        ax.plot(range(T), soc_log[i][:T], color=cols[i],
                alpha=0.8, label=f"B{i+1}")
    ax.axhline(0.2, ls="--", color="red",  alpha=0.4, label="Min SoC")
    ax.axhline(0.8, ls="--", color="blue", alpha=0.4, label="Max SoC")
    ax.set_title("Battery SoC — First 7 Days (Phase 2)")
    ax.set_xlabel("Hour")
    ax.set_ylabel("State of Charge")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("mappo_transfer_phase2.png", dpi=150)
    print("Saved: mappo_transfer_phase2.png")


if __name__ == "__main__":
    evaluate_transfer()
