import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

from citylearn.citylearn import CityLearnEnv
from mappo_agent import MAPPOAgent
from coordinator import Coordinator


# --- HYPERPARAMETERS ---
EPISODES     = 50
GAMMA        = 0.99
LAM          = 0.95
CLIP_EPS     = 0.2
LR           = 1e-4
ENTROPY_COEF = 0.0
N_EPOCHS     = 5
BATCH_SIZE   = 128
HIDDEN_DIM   = 256
COORD_DIM    = 2
SCHEMA       = "citylearn_challenge_2022_phase_1"
STD_START = 0.6    # initial exploration std
STD_END   = 0.25   # final std after all episodes


# Toggle LLM layer here — False = rule-based only (fast, no API calls)
USE_LLM      = False


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- Training MAPPO + Coordinator on: {device} ---")
    print(f"--- LLM coordinator: {'ENABLED' if USE_LLM else 'DISABLED (rule-based only)'} ---\n")

    # ---- 1. Environment ----
    env      = CityLearnEnv(schema=SCHEMA)
    obs_list = env.reset()
    if isinstance(obs_list, tuple):
        obs_list = obs_list[0]

    n_agents       = len(env.buildings)
    raw_obs_dim    = len(obs_list[0])
    aug_obs_dim    = raw_obs_dim + COORD_DIM          # actor input size
    global_obs_dim = aug_obs_dim * n_agents            # critic input size

    print(f"Buildings       : {n_agents}")
    print(f"Raw obs dim     : {raw_obs_dim}")
    print(f"Augmented obs   : {aug_obs_dim}  (+ {COORD_DIM} coordinator signal)")
    print(f"Global obs dim  : {global_obs_dim}\n")

    # ---- 2. Coordinator ----
    coordinator = Coordinator(n_agents=n_agents, use_llm=USE_LLM)

    # ---- 3. Agents ----
    agents = [
        MAPPOAgent(
            agent_id       = i,
            obs_dim        = raw_obs_dim,   # Actor handles +coord_dim internally
            global_obs_dim = global_obs_dim,
            coord_dim      = COORD_DIM,
            lr             = LR,
            gamma          = GAMMA,
            lam            = LAM,
            clip_eps       = CLIP_EPS,
            entropy_coef   = ENTROPY_COEF,
            n_epochs       = N_EPOCHS,
            batch_size     = BATCH_SIZE,
            hidden_dim     = HIDDEN_DIM,
            device         = str(device),
        )
        for i in range(n_agents)
    ]
    print(f"Created {len(agents)} MAPPO agents with coordinator signal\n")

    os.makedirs("mappo_coord_checkpoints", exist_ok=True)
    rewards_history = []

    print("--- Starting Training ---")

    for episode in range(EPISODES):

        std = STD_START - (STD_START - STD_END) * (episode / (EPISODES - 1))

        obs_list = env.reset()
        if isinstance(obs_list, tuple):
            obs_list = obs_list[0]
        coordinator.reset()

        traj = [{
            "obs"       : [],
            "actions"   : [],
            "log_probs" : [],
            "rewards"   : [],
            "values"    : [],
            "global_obs": [],
            "dones"     : [],
        } for _ in range(n_agents)]

        done           = False
        episode_reward = 0.0

        while not done:
            # --- Coordinator produces signal BEFORE agents act ---
            coord_signal = coordinator.get_coordination_signal(env, obs_list)

            # --- Augment each agent's observation ---
            aug_obs_list = [
                np.concatenate([
                    np.array(obs_list[i], dtype=np.float32),
                    coord_signal[i]
                ])
                for i in range(n_agents)
            ]

            # --- Build augmented global obs for critic ---
            global_obs = np.concatenate(aug_obs_list)

            # --- Agents act on augmented obs ---
            actions   = []
            log_probs = []
            values    = []

            for i, agent in enumerate(agents):
                action, lp = agent.select_action(aug_obs_list[i], std=std, deterministic=False)
                value      = agent.get_value(global_obs)
                actions.append(action)
                log_probs.append(lp)
                values.append(value)

            cl_actions = [[float(a)] for a in actions]
            next_obs_list, rewards, done, truncated, info = env.step(cl_actions)

            team_reward     = float(np.mean(rewards))

            # Simultaneous charging penalty
            n_charging = sum(1 for a in actions if float(a) > 0.1)
            if n_charging > 2:
                team_reward -= 0.05 * (n_charging - 2)

            episode_reward += team_reward

            for i in range(n_agents):
                traj[i]["obs"].append(aug_obs_list[i])
                traj[i]["actions"].append(actions[i])
                traj[i]["log_probs"].append(log_probs[i])
                traj[i]["rewards"].append(team_reward)
                traj[i]["values"].append(values[i])
                traj[i]["global_obs"].append(global_obs.copy())
                traj[i]["dones"].append(float(done))

            obs_list = next_obs_list

        # Convert to numpy
        for i in range(n_agents):
            for k in traj[i]:
                traj[i][k] = np.array(traj[i][k], dtype=np.float32)

        # Update agents
        all_losses = []
        for i, agent in enumerate(agents):
            losses = agent.update(traj[i], std=std)
            all_losses.append(losses)

        avg_actor  = np.mean([l["actor_loss"]  for l in all_losses])
        avg_critic = np.mean([l["critic_loss"] for l in all_losses])
        avg_ent    = np.mean([l["entropy"]     for l in all_losses])

        rewards_history.append(episode_reward)
        print(f"Episode {episode+1:3d}/{EPISODES} | "
              f"Reward: {episode_reward:9.2f} | "
              f"ActorL: {avg_actor:.4f} | "
              f"CriticL: {avg_critic:.4f} | "
              f"Entropy: {avg_ent:.4f} | "
              f"LLM calls: {coordinator.llm_calls}")

        if (episode + 1) % 5 == 0:
            for i, agent in enumerate(agents):
                agent.save(f"mappo_coord_checkpoints/agent_{i}_ep{episode+1}.pt")

    print("\n--- Training Complete ---")
    for i, agent in enumerate(agents):
        agent.save(f"mappo_coord_checkpoints/agent_{i}_final.pt")
    print("Final models saved to mappo_coord_checkpoints/")

    plt.figure(figsize=(10, 5))
    plt.plot(rewards_history, alpha=0.4, color="steelblue")
    plt.plot(rewards_history, color="steelblue", lw=2, label="Team Reward")
    plt.title("MAPPO + Coordinator Training — CityLearn")
    plt.xlabel("Episode")
    plt.ylabel("Team Reward")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("mappo_coord_training_curve.png", dpi=150)
    print("Saved: mappo_coord_training_curve.png")


if __name__ == "__main__":
    train()
