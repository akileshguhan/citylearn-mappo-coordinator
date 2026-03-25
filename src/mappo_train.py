import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

from citylearn.citylearn import CityLearnEnv
from mappo_agent import MAPPOAgent


# --- HYPERPARAMETERS ---
EPISODES      = 20
GAMMA         = 0.99
LAM           = 0.95
CLIP_EPS      = 0.2
LR            = 3e-4
ENTROPY_COEF  = 0.01
N_EPOCHS      = 10
BATCH_SIZE    = 64
HIDDEN_DIM    = 256
SCHEMA        = "citylearn_challenge_2022_phase_1"


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- Training MAPPO on: {device} ---")

    # ---- 1. Setup Environment ----
    env = CityLearnEnv(schema=SCHEMA)
    obs_list = env.reset()
    if isinstance(obs_list, tuple):
        obs_list = obs_list[0]

    n_agents       = len(env.buildings)
    obs_dim        = len(obs_list[0])
    global_obs_dim = obs_dim * n_agents

    print(f"Buildings  : {n_agents}")
    print(f"Obs dim    : {obs_dim}")
    print(f"Global dim : {global_obs_dim}")

    # ---- 2. Create one MAPPO agent per building ----
    agents = [
        MAPPOAgent(
            agent_id       = i,
            obs_dim        = obs_dim,
            global_obs_dim = global_obs_dim,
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
    print(f"Created {len(agents)} MAPPO agents\n")

    os.makedirs("mappo_checkpoints", exist_ok=True)
    rewards_history = []

    print("--- Starting MAPPO Training ---")

    for episode in range(EPISODES):

        # Reset environment
        obs_list = env.reset()
        if isinstance(obs_list, tuple):
            obs_list = obs_list[0]

        # Build global obs
        global_obs = np.concatenate([np.array(o, dtype=np.float32)
                                     for o in obs_list])

        # Per-agent trajectory storage
        traj = [{
            "obs"       : [],
            "actions"   : [],
            "log_probs" : [],
            "rewards"   : [],
            "values"    : [],
            "global_obs": [],
            "dones"     : [],
        } for _ in range(n_agents)]

        done          = False
        episode_reward = 0.0

        # ---- Collect trajectory ----
        while not done:
            actions    = []
            log_probs  = []
            values     = []

            for i, agent in enumerate(agents):
                obs_i        = np.array(obs_list[i], dtype=np.float32)
                action, lp   = agent.select_action(obs_i, deterministic=False)
                value        = agent.get_value(global_obs)
                actions.append(action)
                log_probs.append(lp)
                values.append(value)

            # Format actions for CityLearn: [[a1], [a2], ..., [a5]]
            cl_actions = [[float(a)] for a in actions]

            next_obs_list, rewards, done, truncated, info = env.step(cl_actions)

            # Shared team reward = mean of all building rewards
            team_reward = float(np.mean(rewards))
            episode_reward += team_reward

            # Store transition for each agent
            for i in range(n_agents):
                obs_i = np.array(obs_list[i], dtype=np.float32)
                traj[i]["obs"].append(obs_i)
                traj[i]["actions"].append(actions[i])
                traj[i]["log_probs"].append(log_probs[i])
                traj[i]["rewards"].append(team_reward)
                traj[i]["values"].append(values[i])
                traj[i]["global_obs"].append(global_obs.copy())
                traj[i]["dones"].append(float(done))

            # Advance
            obs_list   = next_obs_list
            global_obs = np.concatenate([np.array(o, dtype=np.float32)
                                         for o in obs_list])

        # ---- Convert trajectory to numpy ----
        for i in range(n_agents):
            for k in traj[i]:
                traj[i][k] = np.array(traj[i][k], dtype=np.float32)

        # ---- Update all agents ----
        all_losses = []
        for i, agent in enumerate(agents):
            losses = agent.update(traj[i])
            all_losses.append(losses)

        avg_actor  = np.mean([l["actor_loss"]  for l in all_losses])
        avg_critic = np.mean([l["critic_loss"] for l in all_losses])
        avg_ent    = np.mean([l["entropy"]     for l in all_losses])

        rewards_history.append(episode_reward)
        print(f"Episode {episode+1:3d}/{EPISODES} | "
              f"Reward: {episode_reward:9.2f} | "
              f"ActorL: {avg_actor:.4f} | "
              f"CriticL: {avg_critic:.4f} | "
              f"Entropy: {avg_ent:.4f}")

        # Save checkpoints every 5 episodes
        if (episode + 1) % 5 == 0:
            for i, agent in enumerate(agents):
                agent.save(f"mappo_checkpoints/agent_{i}_ep{episode+1}.pt")

    print("\n--- MAPPO Training Complete ---")

    # Save final models
    for i, agent in enumerate(agents):
        agent.save(f"mappo_checkpoints/agent_{i}_final.pt")
    print("Final models saved to mappo_checkpoints/")

    # Plot training curve
    plt.figure(figsize=(10, 5))
    plt.plot(rewards_history, alpha=0.4, color="steelblue", label="Raw")
    plt.plot(rewards_history, color="steelblue", lw=2, label="Reward")
    plt.title("MAPPO Training — CityLearn Multi-Agent")
    plt.xlabel("Episode")
    plt.ylabel("Team Reward")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("mappo_training_curve.png", dpi=150)
    print("Training curve saved as mappo_training_curve.png")


if __name__ == "__main__":
    train()
