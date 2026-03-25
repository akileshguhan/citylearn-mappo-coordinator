# Hierarchical MAPPO with LLM-Assisted Coordination for Grid Energy Management

This repository implements a **Multi-Agent Proximal Policy Optimization (MAPPO)** reinforcement learning system to optimize battery storage across a multi-building microgrid.

Built on the **CityLearn environment**, the project introduces a novel **Hierarchical Coordinator** featuring:
- A high-speed rule-based layer  
- An optional Large Language Model (LLM) anomaly resolution layer  

The system aims to **reduce peak grid demand and energy costs**.

---

## 🚀 Key Features

### 🧠 Multi-Agent RL (CTDE)
- Centralized Training with Decentralized Execution  
- Central **Critic** evaluates global state of all buildings  
- Local **Actors** act using local observations + coordinator signal  

---

### 🏗️ Hierarchical Coordinator
- Runs before agents act  
- Assigns charge/discharge slots  
- Broadcasts normalized aggregate demand  
- Prevents simultaneous charging spikes  

---

### 🤖 LLM Fallback Layer
- Uses **Anthropic Claude (claude-sonnet)**  
- Triggered during anomalies:
  - ≥ 3 batteries above 70% SOC  
  - Extreme grid stress  
- Dynamically reassigns slots to stabilize demand  

---

### 🔁 Zero-Shot Transfer Learning
- Trained on **CityLearn 2022 Phase 1**  
- Tested on **unseen Phase 2 dataset**  
- No retraining required  

---

## 🧩 System Architecture

### 🔷 Coordinator (`coordinator.py`)
Outputs:
- Slot: `1 (Charge), 0 (Hold), -1 (Discharge)`  
- Normalized aggregate demand  

**Constraint:**
- Max 2 buildings charging simultaneously  

---

### 🔷 MAPPO Agents

#### Actor Network
- Input: 30 (28 features + 2 coordinator signals)  
- Output: Continuous action [-1, 1]  

#### Critic Network
- Input: 150 (all 5 buildings combined)  
- Output: Global value  

#### Optimization
- GAE (Generalized Advantage Estimation)  
- PPO Clipped Objective  

---

## ⚙️ Installation & Setup

### 1. Clone Repository
```bash
git clone https://github.com/YOUR_USERNAME/citylearn-mappo-coordinator.git
cd citylearn-mappo-coordinator
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

> Recommended: Use a virtual environment (venv or conda)

---

### 3. (Optional) Enable LLM
```bash
export ANTHROPIC_API_KEY="your_api_key_here"
```

Then set:
```python
USE_LLM = True
```

---

## ▶️ Usage

### 🏋️ Training
```bash
python src/mappo_coord_train.py
```

Checkpoints saved in:
```
mappo_coord_checkpoints/
```

---

### 📊 Evaluation (Phase 1)
```bash
python src/mappo_coord_evaluate.py
```

---

### 🔁 Zero-Shot Transfer (Phase 2)
```bash
python src/mappo_coord_evaluate_transfer.py
```

---

## 📈 Results

### 🏙️ CityLearn 2022 - Phase 1

| Model                | Reward   |
|---------------------|----------|
| RBC Baseline        | -6336.46 |
| MAPPO + Coordinator | -7439.72 |

**Improvement: ~17.4%**

---

### 🌍 CityLearn 2022 - Phase 2

| Model                | Reward   |
|---------------------|----------|
| RBC Baseline        | -6467.06 |
| MAPPO + Coordinator | -7820.94 |

**Improvement: ~20.9%**

---

### 📌 Note
CityLearn rewards are **negative costs/emissions**:
- More negative = better performance  
- Indicates higher efficiency and savings  

---

## 📁 Repository Structure

```
citylearn-mappo-coordinator/

├── src/
│   ├── mappo_model.py
│   ├── mappo_agent.py
│   ├── coordinator.py
│   ├── mappo_train.py
│   ├── mappo_evaluate.py
│   ├── mappo_coord_train.py
│   ├── mappo_coord_evaluate.py
│   ├── mappo_coord_evaluate_transfer.py
│
├── assets/
├── notebooks/
├── requirements.txt
└── README.md
```

---

## 🙏 Acknowledgments

- CityLearn – Simulation environment  
- Anthropic – Claude LLM API  

---

## 💡 Future Work

- RL-based adaptive coordinator  
- Multi-objective optimization  
- Real-world IoT deployment  

---

## ⭐ Support

If you find this project useful, consider giving it a star!
