import sys
import os
sys.path.insert(0, os.path.abspath("../../ChefsHatGYM/src"))

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from agents.base_agent import BaseAgent


# =====================================================
# Q-Network for Competitive Multi-Agent Learning
# =====================================================

class CompetitiveQNetwork(nn.Module):

    def __init__(self, state_size=228, action_size=200):
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(state_size, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, action_size)
        )

    def forward(self, x):
        return self.model(x)


# =====================================================
# DQN Agent – Opponent Modelling Variant
# =====================================================

class CompetitiveDQNAgent(BaseAgent):

    def __init__(self, name, log_directory, learning_rate=1e-3):

        super().__init__(name=name, log_directory=log_directory)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Networks
        self.policy_network = CompetitiveQNetwork().to(self.device)
        self.target_network = CompetitiveQNetwork().to(self.device)
        self.target_network.load_state_dict(self.policy_network.state_dict())

        self.optimizer = optim.Adam(self.policy_network.parameters(),
                                    lr=learning_rate)

        # Hyperparameters
        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.05

        # Replay Buffer
        self.replay_memory = []
        self.batch_size = 64
        self.target_update_interval = 200
        self.update_counter = 0

        # Temporary storage
        self.previous_state = None
        self.previous_action = None

        # Metrics
        self.current_match_reward = 0
        self.total_reward = 0
        self.match_count = 0
        self.win_count = 0
        self.latest_loss = 0

        self.reward_history = []
        self.win_rate_history = []
        self.loss_history = []

        self.global_step_counter = 0


    # =====================================================
    # ACTION SELECTION (Masked ε-Greedy)
    # =====================================================

    def get_action(self, observation):

        state_array = np.array(observation, dtype=np.float32)
        state_tensor = torch.FloatTensor(state_array).unsqueeze(0).to(self.device)

        # Legal action mask (ChefsHat specific)
        action_mask = state_array[28:]
        legal_actions = np.where(action_mask == 1)[0]

        if len(legal_actions) == 0:
            return 0

        # Exploration vs Exploitation
        if np.random.rand() < self.epsilon:
            selected_action = int(np.random.choice(legal_actions))
        else:
            with torch.no_grad():
                q_values = self.policy_network(state_tensor).cpu().numpy()[0]

            masked_q = np.full_like(q_values, -1e9)
            masked_q[legal_actions] = q_values[legal_actions]
            selected_action = int(np.argmax(masked_q))

        self.previous_state = state_array
        self.previous_action = selected_action

        return selected_action


    # =====================================================
    # REWARD PROCESSING & EXPERIENCE STORAGE
    # =====================================================

    def get_reward(self, info):

        self.global_step_counter += 1

        reward = info.get("reward", 0)
        next_state = info.get("observation", None)

        if next_state is None:
            return

        if isinstance(next_state, dict):
            try:
                next_state = np.concatenate([
                    next_state.get("hand", []),
                    next_state.get("board", []),
                    np.ones(200)
                ])
            except:
                return

        next_state = np.array(next_state, dtype=np.float32)

        self.current_match_reward += reward
        self.total_reward += reward

        # Store experience
        if self.previous_state is not None:

            self.replay_memory.append((
                self.previous_state,
                self.previous_action,
                reward,
                next_state,
                False
            ))

            if len(self.replay_memory) > 20000:
                self.replay_memory.pop(0)

            if len(self.replay_memory) >= self.batch_size:
                self._train_step()

        # Detect end of match
        if info.get("next_player", "X") is None:

            self.match_count += 1

            if reward > 0:
                self.win_count += 1

            self.reward_history.append(self.current_match_reward)
            self.win_rate_history.append(
                self.win_count / self.match_count
            )
            self.loss_history.append(self.latest_loss)

            if self.match_count % 10 == 0:
                print(f"\nMatch {self.match_count}")
                print(f"Avg Reward (last 10): "
                      f"{np.mean(self.reward_history[-10:]):.2f}")
                print(f"Win Rate: {self.win_rate_history[-1]:.3f}")
                print(f"Replay Size: {len(self.replay_memory)}")
                print(f"Loss: {self.latest_loss:.5f}")
                print(f"Epsilon: {self.epsilon:.3f}")

            self.current_match_reward = 0


    # =====================================================
    # TRAINING STEP (DQN)
    # =====================================================

    def _train_step(self):

        indices = np.random.choice(len(self.replay_memory),
                                   self.batch_size,
                                   replace=False)

        batch = [self.replay_memory[i] for i in indices]
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)

        current_q = self.policy_network(states).gather(
            1, actions.unsqueeze(1)
        ).squeeze()

        next_q = self.target_network(next_states).max(1)[0]
        target_q = rewards + self.gamma * next_q * (1 - dones)

        loss = nn.MSELoss()(current_q, target_q.detach())

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.latest_loss = loss.item()

        # Epsilon decay
        self.epsilon = max(self.epsilon_min,
                           self.epsilon * self.epsilon_decay)

        # Target update
        self.update_counter += 1
        if self.update_counter % self.target_update_interval == 0:
            self.target_network.load_state_dict(
                self.policy_network.state_dict()
            )


    # =====================================================
    # SAVE MODEL
    # =====================================================

    def save_model(self, file_path):
        torch.save(self.policy_network.state_dict(), file_path)