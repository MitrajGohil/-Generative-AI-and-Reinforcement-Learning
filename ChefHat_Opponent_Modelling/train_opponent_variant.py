import sys
import os
import asyncio
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath("../ChefsHatGYM/src"))
sys.path.insert(0, os.path.abspath("."))

from rooms.room import Room
from agents.random_agent import RandomAgent
from my_agents.dqn_competitive_agent import CompetitiveDQNAgent
from my_agents.opponent_pretraining import opponent_behaviour_cloning


# ---------------- EXPERIMENT CONFIG ---------------- #

USE_BEHAVIOUR_CLONING = True
PRETRAIN_MATCHES = 50
TOTAL_TRAIN_MATCHES = 200
EVALUATION_MATCHES = 20
EVALUATION_INTERVAL = 50


async def main():

    print("\nChef's Hat – Opponent Modelling Variant\n")

    training_room = Room(
        run_remote_room=False,
        room_name="opponent_training_room",
        max_matches=TOTAL_TRAIN_MATCHES
    )

    learning_agent = CompetitiveDQNAgent(
        name="RL_Agent",
        log_directory=training_room.room_dir
    )

    baseline_opponents = [
        RandomAgent(name=f"RandomOpp{i}",
                    log_directory=training_room.room_dir)
        for i in range(3)
    ]

    training_room.connect_player(learning_agent)
    for opp in baseline_opponents:
        training_room.connect_player(opp)

    # -------- OPTIONAL OPPONENT-AWARE PRETRAIN --------

    if USE_BEHAVIOUR_CLONING:
        print("Running opponent-aware behaviour cloning...")
        training_room.max_matches = PRETRAIN_MATCHES
        await opponent_behaviour_cloning(
            learning_agent,
            training_room,
            PRETRAIN_MATCHES
        )
        print("Pretraining complete\n")

    # -------- MAIN TRAINING LOOP --------

    performance_curve = []
    training_steps = []
    matches_played = 0

    while matches_played < TOTAL_TRAIN_MATCHES:

        training_room.max_matches = EVALUATION_INTERVAL
        await training_room.run()

        matches_played += EVALUATION_INTERVAL
        print(f"Training Progress: {matches_played}/{TOTAL_TRAIN_MATCHES}")

        # ---- Evaluation Phase ----

        learning_agent.exploration_rate = 0.0

        evaluation_room = Room(
            run_remote_room=False,
            room_name=f"eval_{matches_played}",
            max_matches=EVALUATION_MATCHES
        )

        evaluation_room.connect_player(learning_agent)

        eval_opponents = [
            RandomAgent(name=f"EvalRandom{i}",
                        log_directory=evaluation_room.room_dir)
            for i in range(3)
        ]

        for opp in eval_opponents:
            evaluation_room.connect_player(opp)

        await evaluation_room.run()

        wins = sum(
            1 for m in evaluation_room.match_history
            if m["winner"] == "RL_Agent"
        )

        win_rate = wins / len(evaluation_room.match_history)
        performance_curve.append(win_rate)
        training_steps.append(matches_played)

        print(f"Evaluation Win Rate: {win_rate:.3f}\n")

        learning_agent.exploration_rate = max(
            learning_agent.exploration_min,
            learning_agent.exploration_rate
        )

    learning_agent.save_model("opponent_variant_dqn.pth")

    plt.figure()
    plt.plot(training_steps, performance_curve)
    plt.xlabel("Training Matches")
    plt.ylabel("Win Rate vs Random Opponents")
    plt.title("Opponent Modelling Learning Curve")
    plt.savefig("opponent_learning_curve.png")
    plt.show()

    print("Training Complete")
    print("Model saved: opponent_variant_dqn.pth")
    print("Learning curve saved.")
    

asyncio.run(main())