import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from collections import deque
import random
import time

# 하이퍼파라미터
EPISODES = 100000
GAMMA = 0.99
LR = 2e-5
BATCH_SIZE = 2048
PPO_EPOCHS = 10
CLIP_EPS = 0.1

# 임시 환경으로 state_dim, action_dim 추출, 이후 환경은 random
tmp_env = gym.make("LunarLander-v3")
state_dim = tmp_env.observation_space.shape[0]
action_dim = tmp_env.action_space.n
tmp_env.close()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)
if torch.cuda.is_available():
    print("GPU name:", torch.cuda.get_device_name(0))
else:
    print("CUDA is NOT available!")

class PolicyNet(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(128, action_dim)
        self.value_head = nn.Linear(128, 1)

    def forward(self, x):
        x = self.fc(x)
        return self.policy_head(x), self.value_head(x)

    def act(self, state):
        state = torch.FloatTensor(state).unsqueeze(0).to(device)
        logits, value = self.forward(state)
        probs = torch.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        return action.item(), dist.log_prob(action), value.squeeze(0)


N_FRAMES = 4

policy = PolicyNet(state_dim * N_FRAMES, action_dim).to(device)
optimizer = optim.Adam(policy.parameters(), lr=LR)

def compute_gae(rewards, values, dones, gamma=GAMMA, lam=0.95):
    values = values + [0]
    gae = 0
    returns = []
    for step in reversed(range(len(rewards))):
        delta = rewards[step] + gamma * values[step + 1] * (1 - dones[step]) - values[step]
        gae = delta + gamma * lam * (1 - dones[step]) * gae
        returns.insert(0, gae + values[step])
    return returns

def moving_average(data, window_size=50):
    return np.convolve(data, np.ones(window_size)/window_size, mode='valid')

episode_rewards = []
policy_losses = []
value_losses = []
entropies = []

for episode in range(EPISODES):
    # --- 환경 파라미터 샘플링 ---
    gravity = np.random.normal(loc=-9.8, scale=1.0)          # 평균 -9.5, 표준편차 1.0
    gravity = np.clip(gravity, -12.0 + 1e-5, 0.0 - 1e-5)     # -12.0 < gravity < 0.0
    
    wind_power = np.random.normal(loc=10.0, scale=5.0)       # 평균 10, 표준편차 5.0
    wind_power = np.clip(wind_power, 0.0, 20.0)              # 0.0 ~ 20.0

    turbulence_power = np.random.normal(loc=0.5, scale=1.5)  # 평균 1, 표준편차 1.0
    turbulence_power = np.clip(turbulence_power, 0.0, 2.0)   # 0.0 ~ 2.0



    # 환경 재생성
    env = gym.make(
        "LunarLander-v3",
        render_mode="rgb_array",
        gravity=gravity,
        enable_wind=True if wind_power != 0 else False,
        wind_power=wind_power,
        turbulence_power=turbulence_power
    )

    states, actions, log_probs, rewards, dones, values = [], [], [], [], [], []
    frames = []
    state, _ = env.reset()
    total_reward = 0
    done = False

    # 상태 버퍼 초기화
    state_buffer = deque(maxlen=N_FRAMES)

    # Rollout
    while not done:
        frame = env.render()
        if episode % 100 == 0:
            frames.append(frame)

        # 상태 버퍼 업데이트
        state_buffer.append(state)
        if len(state_buffer) < N_FRAMES:
            # 버퍼가 채워지지 않았다면 패딩 (0으로 채움)
            padded_state = np.zeros((N_FRAMES - len(state_buffer), state_dim))
            stacked_state = np.vstack([padded_state, np.array(state_buffer)])
        else:
            # 버퍼가 채워졌다면 그대로 사용
            stacked_state = np.array(state_buffer)

        # 상태 결합 (1D로 변환)
        stacked_state = stacked_state.flatten()

        # 정책 네트워크에서 행동 선택
        action, log_prob, value = policy.act(stacked_state)

        next_state, reward, terminated, truncated, _ = env.step(action)
        done_flag = terminated or truncated

        # --- Reward shaping 시작 ---
        # state: [x, y, x_dot, y_dot, angle, angle_dot, left_leg, right_leg]
        shaping = (
            -100 * np.sqrt(next_state[0] ** 2 + next_state[1] ** 2)  # 위치
            - 100 * np.sqrt(next_state[2] ** 2 + next_state[3] ** 2)  # 속도
            - 100 * abs(next_state[4])  # 각도
            + 10 * next_state[6]  # 왼쪽 다리 접지
            + 10 * next_state[7]  # 오른쪽 다리 접지
        )
        time_penalty = -0.1
        if next_state[6] and next_state[7]:
            shaping += 50
        reward += shaping * 0.02 + time_penalty
        # --- Reward shaping 끝 ---

        states.append(stacked_state)  # 결합된 상태 저장
        actions.append(action)
        log_probs.append(log_prob)
        rewards.append(reward)
        dones.append(done_flag)
        values.append(value.item())

        state = next_state
        total_reward += reward
        done = done_flag


    # # Rollout
    # while not done:
    #     frame = env.render()
    #     if episode % 100 == 0:
    #         frames.append(frame)
    #     action, log_prob, value = policy.act(state)
    #     next_state, reward, terminated, truncated, _ = env.step(action)
    #     done_flag = terminated or truncated

    #     # --- Reward shaping 시작 ---
    #     # state: [x, y, x_dot, y_dot, angle, angle_dot, left_leg, right_leg]
    #     # 착륙지점(0,0)에 가까울수록 보상
    #     shaping = (
    #         -100 * np.sqrt(next_state[0] ** 2 + next_state[1] ** 2)  # 위치
    #         - 100 * np.sqrt(next_state[2] ** 2 + next_state[3] ** 2)  # 속도
    #         - 100 * abs(next_state[4])  # 각도
    #         + 10 * next_state[6]  # 왼쪽 다리 접지
    #         + 10 * next_state[7]  # 오른쪽 다리 접지
    #     )
    #     time_penalty = -0.1
    #     # 착지 성공 시 추가 보상
    #     if next_state[6] and next_state[7]:
    #         shaping += 50
    #     reward += shaping * 0.02 + time_penalty
    #     # --- Reward shaping 끝 ---

    #     states.append(state)
    #     actions.append(action)
    #     log_probs.append(log_prob)
    #     rewards.append(reward)
    #     dones.append(done_flag)
    #     values.append(value.item())

    #     state = next_state
    #     total_reward += reward
    #     done = done_flag
        
    if episode % 1000 == 0 and len(frames) > 0:
        import imageio
        imageio.mimsave(f'ppo_lunarlander_episode_{episode}.gif', frames, fps=30)
        frames = []

    # Advantage 계산
    returns = compute_gae(rewards, values, dones)
    returns = torch.FloatTensor(returns).to(device)
    values = torch.FloatTensor(values).to(device)
    advantages = returns - values

    # PPO 업데이트
    states_tensor = torch.FloatTensor(states).to(device)
    actions_tensor = torch.LongTensor(actions).to(device)
    old_log_probs_tensor = torch.stack(log_probs).detach().to(device)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    advantages = advantages.to(device)

    for _ in range(PPO_EPOCHS):
        logits, value_preds = policy(states_tensor)
        probs = torch.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        new_log_probs = dist.log_prob(actions_tensor)
        entropy = dist.entropy().mean()

        ratio = (new_log_probs - old_log_probs_tensor).exp()
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()
        value_loss = nn.MSELoss()(value_preds.squeeze(-1), returns)
        loss = policy_loss + 0.5 * value_loss - 0.1 * entropy

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        policy_losses.append(policy_loss.item())
        value_losses.append(value_loss.item())
        entropies.append(entropy.item())

    print(f"Episode {episode}, Reward: {total_reward}")
    episode_rewards.append(total_reward)

env.close()

# --- 학습 결과 시각화 ---
plt.figure(figsize=(14, 10))

# 1. Episode Reward
plt.subplot(2,2,1)
plt.plot(episode_rewards, label="Reward")
if len(episode_rewards) >= 50:
    plt.plot(range(49, len(episode_rewards)), moving_average(episode_rewards, 50), label="Moving Avg (50)")
plt.title("Episode Reward")
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.legend()
plt.grid()

# 2. Policy Loss
plt.subplot(2,2,2)
plt.plot(policy_losses, label="Policy Loss")
if len(policy_losses) >= 500:
    plt.plot(range(499, len(policy_losses)), moving_average(policy_losses, 500), label="Moving Avg (500)")
plt.title("Policy Loss")
plt.xlabel("Update Step")
plt.ylabel("Loss")
plt.legend()
plt.grid()

# 3. Value Loss
plt.subplot(2,2,3)
plt.plot(value_losses, label="Value Loss")
if len(value_losses) >= 500:
    plt.plot(range(499, len(value_losses)), moving_average(value_losses, 500), label="Moving Avg (500)")
plt.title("Value Loss")
plt.xlabel("Update Step")
plt.ylabel("Loss")
plt.legend()
plt.grid()

# 4. Entropy
plt.subplot(2,2,4)
plt.plot(entropies, label="Entropy")
if len(entropies) >= 500:
    plt.plot(range(499, len(entropies)), moving_average(entropies, 500), label="Moving Avg (500)")
plt.title("Policy Entropy")
plt.xlabel("Update Step")
plt.ylabel("Entropy")
plt.legend()
plt.grid()

plt.tight_layout()
plt.savefig("ppo_metrics.png")
plt.show()

# --- 학습된 policy 저장 ---
torch.save(policy.state_dict(), "ppo_lunarlander_policy.pt")
print("Policy saved to ppo_lunarlander_policy.pt")