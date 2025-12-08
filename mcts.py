# mcts.py
import math
import random

def mcts(board, player_to_move, *, legal_actions, apply_action, 
              terminal_state, reward, O=1, X=2, 
              n_simulations=1000, c=1.4, rollout_steps=200, seed=None,
              progress_callback=None):
    """
    uses environment functions 
    uses intermediate functions: 
      key(board, player) 
      uct_score(state, action) 
      rollout(board, player) 
      
    :returns: the action you're supposed to play (in the form of a flat index) 
    """

    rng = random.Random(seed) 

    def key(board_, player_):
        """
        flattens the board into cells 
        packages it together with a player_to_move 
        """
        key = (tuple(board_.flatten()), int(player_))
        return key 

    visits_per_state = {} 
    # total reward per state across rollouts 
    total_reward_across_rolls = {}
    # children are supposed to be {action: next state} 
    children = {}
    actions_unexpanded = {}
                
    # selecting based on the uct score 
    def uct_score(state, action):
        next_state = children[state][action]
      
        if visits_per_state.get(next_state, 0) == 0:
            return float("inf")
          
        # total_reward_per_state/visits_per_state
        avg =  (total_reward_across_rolls[next_state] / visits_per_state[next_state]) 
        # c by root of log(visits to parent/visits to child) 
        bonus = c * math.sqrt(math.log(visits_per_state.get(state, 0) + 1) / visits_per_state[next_state]) 
        uct = avg + bonus  
        return uct 
    
    def heuristic(board_, preference_amplitude=2):
        """
        the logic: 
        disregard the blocked lines, treat lines with Xs as bad and those with Os as most promising 
        the more os/xs --> the scores reflect that 
        :param preference_amplitude: how much we value the most promising action/dislike the least promising action
        :returns: a value in [0,1] that represents the estimated chance O will win
        """
        if terminal_state(board_):
            return float(reward(board_))

        n = board_.shape[0]

        lines = []
        # rows
        for i in range(n):
            lines.append(board_[i, :])
        # cols
        for j in range(n):
            lines.append(board_[:, j])
        # diags
        lines.append(board_.diagonal())
        lines.append(board_[::-1, :].diagonal())

        score = 0.0
        for line in lines:
            # calculates the sums of os and xs 
            o = int((line == O).sum())
            x = int((line == X).sum())
            e = int((line == 0).sum())

            # acting upon a blocked line is futile
            if o > 0 and x > 0:
                continue

            # O-only lines are good 
            if x == 0 and o > 0:
                if o == 1 and e >= 2:
                    # good-ish 
                    score += o
                elif o == 2 and e >= 1:
                    # great 
                    score += o*preference_amplitude

            # X-only lines are bad 
            if o == 0 and x > 0:
                if x == 1 and e >= 2:
                    # bad-ish
                    score -= x 
                elif x == 2 and e >= 1:
                    # real bad 
                    score -= x*preference_amplitude

        # map score -> [0,1]
        return 1.0 / (1.0 + math.exp(-score))

    def rollout(board, player):
        """
        rolls out while the game is on AND we haven't reached the max rollout steps AND there's no draw 
        models the opponent's actions as random choice 
        applies the action to the board, sets it to the next stage and updates the step
        :returns: the updated board
        """
        steps = 0
      
        while (not terminal_state(board)) and steps < rollout_steps:
            actions = legal_actions(board)
            if not actions: # draw 
                break
            action = rng.choice(actions) 
            board, player = apply_action(board, player, action)
            steps += 1
        return reward(board)
    
    # setting the root of the tree 
    root = key(board, player_to_move)

    for sim in range(n_simulations):
        # stop if we ever reach the terminal state or draw! 

        # selecting 
        board_copy = board.copy()
        player = player_to_move
        path = []
        state = key(board_copy, player)

        while True:
            # first state 
            path.append(state)

            if terminal_state(board_copy):
                break

            # X chooses randomly  (mb make that into a function later)
            if player == X:
                actions = legal_actions(board_copy)
                if not actions: # draw 
                    break
                action = rng.choice(actions)
                board_copy, player = apply_action(board_copy, player, action)
                state = key(board_copy, player)
                continue

            # O's decision node
            if state not in actions_unexpanded:
                actions_unexpanded[state] = legal_actions(board_copy)
                children.setdefault(state, {})

            # we expand if possible
            if actions_unexpanded[state]:
                # we get the last action added 
                # expand with a random unexpanded action
                rand = rng.randrange(len(actions_unexpanded[state]))
                action = actions_unexpanded[state].pop(rand)
                # save the board state corresponding to that action 
                board_copy, player = apply_action(board_copy, player, action)
                next_state = key(board_copy, player)
                children[state][action] = next_state
                state = next_state
                path.append(state)
                break

            if not children[state]:
                break
                # otherwise we select by UCT
            action = max(children[state].keys(), key=lambda by_action: uct_score(state, by_action))
            board_copy, player = apply_action(board_copy, player, action)
            state = key(board_copy, player)

        # rollout: random actions 
        #rollout_reward = rollout(board_copy, player)
        rollout_reward = heuristic(board_copy)

        # backpropagate the reward 
        for states in path:

            visits_per_state[states] = visits_per_state.get(states, 0) + 1
            total_reward_across_rolls[states] = total_reward_across_rolls.get(states, 0.0) + rollout_reward

        # optional progress callback: report root-child visit counts after this simulation
        if progress_callback is not None:
            root_children = children.get(root, {})
            # visits for each root child action (action -> visits of the child state)
            child_visits = {action: visits_per_state.get(root_children[action], 0) for action in root_children}
            try:
                progress_callback(sim + 1, child_visits)
            except Exception:
                # don't let callback exceptions break the search
                pass

    # choosing the most-visited child from root
    if root not in children or not children[root]:
        actions = legal_actions(board)
        return rng.choice(actions)

    best_action = max(children[root].keys(), key=lambda by_action: visits_per_state.get(children[root][by_action], 0))
    return best_action
