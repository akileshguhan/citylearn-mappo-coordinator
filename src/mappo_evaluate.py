import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from citylearn.citylearn import CityLearnEnv
from mappo_agent import MAPPOAgent

SCHEMA = "citylearn_challenge_2022_phase_1"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_agents(n_agents, obs_dim, global_obs_dim, path_template):
    agents = []
    for i in range(n_agents):
        agent = MAPPOAgent(agent_id=i, obs_dim=obs_dim,
                           global_obs_dim=global_obs_dim, device=str(DEVICE))
        agent.load(path_template.format(i))
        agents.append(agent)
    return agents


def run_mappo(env, agents):
    obs_list = env.reset()
    if isinstance(obs_list, tuple):
        obs_list = obs_list[0]
    n_agents   = len(agents)
    done       = False
    total      = 0.0
    soc_log    = [[] for _ in range(n_agents)]
    reward_log = []

    while not done:
        global_obs = np.concatenate([np.array(o, dtype=np.float32) for o in obs_list])
        actions = []
        for i, agent in enumerate(agents):
            obs_i     = np.array(obs_list[i], dtype=np.float32)
            action, _ = agent.select_action(obs_i, deterministic=True)
            actions.append(action)

        cl_actions = [[float(a)] for a in actions]
        next_obs_list, rewards, done, truncated, info = env.step(cl_actions)

        team_reward = float(np.mean(rewards))
        total      += team_reward
        reward_log.append(team_reward)

        # SoC: read last non-zero value from history array
        for i, building in enumerate(env.buildings):
            try:
                soc_arr = building.electrical_storage.soc
                nonzero = soc_arr[soc_arr > 0]
                soc_val = float(nonzero[-1]) if len(nonzero) > 0 else 0.0
                soc_log[i].append(soc_val)
            except:
                soc_log[i].append(0.5)

        obs_list = next_obs_list

    return total, soc_log, reward_log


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
    print("  MAPPO Evaluation & Comparison")
    print("=" * 60)

    env      = CityLearnEnv(schema=SCHEMA)
    obs_list = env.reset()
    if isinstance(obs_list, tuple):
        obs_list = obs_list[0]

    n_agents       = len(env.buildings)
    obs_dim        = len(obs_list[0])
    global_obs_dim = obs_dim * n_agents

    agents = load_agents(n_agents, obs_dim, global_obs_dim,
                         "mappo_checkpoints/agent_{}_final.pt")

    # RBC — controls all 5 buildings, reward is mean per step → total is per-building scale
    print("Running RBC baseline...")
    rbc_reward = run_rbc(env)
    print(f"  RBC Total Reward: {rbc_reward:.2f}")

    # MAPPO — controls all 5 buildings, reward is also mean per step → same scale as RBC
    print("Running MAPPO...")
    mappo_reward, soc_log, reward_log = run_mappo(env, agents)
    print(f"  MAPPO Total Reward: {mappo_reward:.2f}")

    # DQN — controls 1 building only, reward is that building's raw reward
    # To make fair: run RBC on building 1 only for DQN's baseline
    dqn_reward   = -7492.74   # from your DQN training (single building)
    dqn_baseline = -9759.64   # random baseline from your DQN evaluate.py

    rbc_vs_mappo = (mappo_reward - rbc_reward) / abs(rbc_reward) * 100
    rbc_vs_dqn   = (dqn_reward   - dqn_baseline) / abs(dqn_baseline) * 100

    print("\n" + "=" * 60)
    print("  FINAL COMPARISON")
    print("=" * 60)
    print(f"\n  Single-Agent (Building 1 only):")
    print(f"    Random Baseline : {dqn_baseline:.2f}")
    print(f"    DQN Agent       : {dqn_reward:.2f}  ({rbc_vs_dqn:+.1f}% vs random)")

    print(f"\n  Multi-Agent (All 5 buildings):")
    print(f"    RBC Baseline    : {rbc_reward:.2f}")
    print(f"    MAPPO Agents    : {mappo_reward:.2f}  ({rbc_vs_mappo:+.1f}% vs RBC)")
    print("=" * 60)

    # ---- Plot 1: Side-by-side grouped bar ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("DQN vs MAPPO — CityLearn Energy Management",
                 fontsize=13, fontweight="bold")

    ax = axes[0]
    x  = np.arange(2)
    w  = 0.35
    b1 = ax.bar(x - w/2, [dqn_baseline, rbc_reward],   w, label="Baseline", color="gray",       alpha=0.8, edgecolor="black")
    b2 = ax.bar(x + w/2, [dqn_reward,   mappo_reward], w, label="RL Agent",  color=["steelblue","darkorange"], alpha=0.8, edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels(["DQN\n(1 building)", "MAPPO\n(5 buildings)"])
    ax.set_title("Baseline vs RL Agent Reward")
    ax.set_ylabel("Total Episode Reward (higher = better)")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() - abs(bar.get_height()) * 0.04,
                f"{bar.get_height():.0f}",
                ha="center", va="top", fontsize=9, color="white")

    # ---- SoC plot ----
    ax   = axes[1]
    T    = min(168, len(soc_log[0]))
    cols = ["steelblue", "darkorange", "green", "crimson", "purple"]
    for i in range(n_agents):
        ax.plot(range(T), soc_log[i][:T], color=cols[i],
                alpha=0.8, label=f"Building {i+1}")
    ax.axhline(0.2, ls="--", color="red",  alpha=0.4, label="Min SoC")
    ax.axhline(0.8, ls="--", color="blue", alpha=0.4, label="Max SoC")
    ax.set_title("MAPPO — Battery SoC (First 7 Days)")
    ax.set_xlabel("Hour")
    ax.set_ylabel("State of Charge")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("mappo_vs_dqn.png", dpi=150)
    print("\nSaved: mappo_vs_dqn.png")

    # ---- Plot 2: Step rewards ----
    plt.figure(figsize=(12, 4))
    plt.plot(reward_log, color="darkorange", alpha=0.6, lw=1)
    plt.title("MAPPO — Step Reward over Full Episode")
    plt.xlabel("Timestep (hours)")
    plt.ylabel("Team Reward")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("mappo_step_rewards.png", dpi=150)
    print("Saved: mappo_step_rewards.png")


if __name__ == "__main__":
    evaluate()
