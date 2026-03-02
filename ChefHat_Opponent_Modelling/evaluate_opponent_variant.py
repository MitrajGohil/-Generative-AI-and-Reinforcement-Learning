import sys
import os
sys.path.append(os.path.abspath("../ChefsHatGYM/src"))

import asyncio
import torch
import numpy as np

from rooms.room import Room
from agents.random_agent import RandomAgent
from my_agents.dqn_competitive_agent import CompetitiveDQNAgent


np.random.seed(42)
torch.manual_seed(42)


async def evaluate_agent():

    evaluation_room = Room(
        run_remote_room=False,
        room_name="opponent_eval_room",
        max_matches=20
    )

    trained_agent = CompetitiveDQNAgent(
        name="RL_Agent",
        log_directory=evaluation_room.room_dir
    )

    trained_agent.policy_network.load_state_dict(
        torch.load("opponent_variant_dqn.pth",
                   map_location=trained_agent.device)
    )

    trained_agent.exploration_rate = 0.0

    test_opponents = [
        RandomAgent(name=f"TestRandom{i}",
                    log_directory=evaluation_room.room_dir)
        for i in range(3)
    ]

    evaluation_room.connect_player(trained_agent)
    for opp in test_opponents:
        evaluation_room.connect_player(opp)

    await evaluation_room.run()

    wins = sum(
        1 for m in evaluation_room.match_history
        if m["winner"] == "RL_Agent"
    )

    total = len(evaluation_room.match_history)
    win_rate = wins / total if total > 0 else 0

    print("Total Matches:", total)
    print("Total Wins:", wins)
    print("Final Win Rate:", round(win_rate, 3))
    print("Final Scores:", evaluation_room.final_scores)


asyncio.run(evaluate_agent())