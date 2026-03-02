import torch
import torch.nn as nn
import numpy as np


# =====================================================
# Behaviour Cloning Against Opponent Baselines
# =====================================================

async def opponent_behaviour_cloning(agent,
                                     room,
                                     pretrain_matches=200):

    print("Starting Opponent-Aware Behaviour Cloning...")

    collected_states = []
    collected_actions = []

    original_match_limit = room.max_matches
    room.max_matches = pretrain_matches

    # Run environment to collect transitions
    await room.run()

    for experience in agent.replay_memory:
        state, action, _, _, _ = experience
        collected_states.append(state)
        collected_actions.append(action)

    if len(collected_states) == 0:
        print("No data collected for pretraining.")
        room.max_matches = original_match_limit
        return

    states_tensor = torch.FloatTensor(collected_states).to(agent.device)
    actions_tensor = torch.LongTensor(collected_actions).to(agent.device)

    optimizer = torch.optim.Adam(agent.policy_network.parameters(),
                                 lr=1e-3)

    loss_function = nn.CrossEntropyLoss()

    for epoch in range(10):
        logits = agent.policy_network(states_tensor)
        loss = loss_function(logits, actions_tensor)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    room.max_matches = original_match_limit

    print("Behaviour cloning pretraining complete.")