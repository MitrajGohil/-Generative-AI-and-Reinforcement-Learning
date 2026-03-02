# Chef's Hat – Opponent Modelling Variant

Name: Mitrajsinh R Gohil  
Student ID: 16641428  
Variant: ID mod 7 = 1 (Opponent Modelling)

## Environment
- Official ChefsHatGYM repository used
- Reproducible seed: 42

## State Representation
- Flattened observation vector (size 228)
- Includes action mask

## Action Strategy
- Masked epsilon-greedy
- Legal actions only

## Reward Usage
- Sparse match-level reward
- Accumulated per episode

## Algorithm
- Deep Q-Network (DQN)
- Target network stabilisation
- Experience replay

## Opponent Modelling Strategy
- Training against Random agents
- Behaviour cloning pretraining
- Evaluation vs unseen Random agents

## Evaluation Metrics
- Win rate
- Average reward
- Loss tracking
- Learning curve

## Limitations
- No explicit opponent embedding
- Possible overfitting to Random agents