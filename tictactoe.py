import numpy as np
import random
import matplotlib.pyplot as plt
from mcts import mcts 

N = 3       
K = 3    # number of consequtive cells   
EMPTY = 0
O = 1    # me 
X = 2    # agent 

# helpers 
def idx(i, j, n=N):
    """
    maps (i, j) in {1..n} x {1..n} to a flat index in {0..n*n-1}.
    """
    flat = (i - 1) * n + (j - 1)
    return flat

def inv_idx(flat, n=N):
    """
    inverse mapping: from a flat index to (i, j) 
    """
    (i, j) = (flat // n) + 1, (flat % n) + 1
    return (i, j)

def game_over(board, k=K):
    """
    :returns: (winner, direction, start_cell), where 
      winner: O (1) or X (2) or 0 for draw or None if game not finished
      direction: 'row'|'col'|'diag'|'anti' or None
      start_cell: (i, j) 1-based start of the winning k-segment, or None
    """
    n = board.shape[0]
    # a helper for finding a win 
    def is_win_from(row, column, dr, dc, player):
        """
        row: row 
        column: column 
        dr: direction row 
        dc: direction column 
        verifies that there are K marks starting at cell (r, c) in a given direction 
        & they belong to the specified player 
        """
        for t in range(k):
            row_index = row + t * dr
            column_index = column + t * dc
            if board[row_index, column_index] != player:
                return False
        return True

    # scan all possible k-length segments in 4 directions
    directions = [
        ("row",  0,  1),
        ("col",  1,  0),
        ("diag", 1,  1),
        ("anti", 1, -1),
    ]
    
    for row in range(n):
        for column in range(n):
            player = board[row, column]
            if player == EMPTY:
                continue
            for name, dr, dc in directions:
                row_index = row + (k - 1) * dr
                column_index = column + (k - 1) * dc
                # bounds check 
                if 0 <= row_index < n and 0 <= column_index <  n:
                    if is_win_from(row, column, dr, dc, player):
                        # win found, return player, name of the direction, coordinates adjusted for readability 
                        return int(player), name, (row + 1, column + 1)

    # draw
    if not (board == EMPTY).any():
        return 0, None, None

    # not finished
    return None, None, None

# general functions 
def reset(n=N):
    """
    returns: (board, next_move_player).
    """
    board = np.zeros((n, n), dtype=int)
    # starting in the centre 
    c = n // 2
    board[c, c] = X
    next_move_player = O
    return board, next_move_player
    

def legal_actions(board):
    """
    :returns: legal actions as flat indices (0..n*n-1)
    """
    n = board.shape[0]
    empties = np.argwhere(board == EMPTY)
    return [idx(int(r) + 1, int(c) + 1, n) for r, c in empties]

def apply_action(board, player_to_move, action):
    """
    transition function between states
    :returns: (new_board, next_player)
    """
    n = board.shape[0]
    i, j = inv_idx(action, n)      
    # row, column 
    r, c = i - 1, j - 1      
    new_board = board.copy()
    new_board[r, c] = player_to_move
    return new_board, (X if player_to_move == O else O)

def terminal_state(board):
    """
    checks whether there is a winner 
    """
    w, _, _ = game_over(board, K)
    return (w is not None)

def reward(board):
    """
    returns the reward based on the user's POV 
    """
    w, _, _ = game_over(board, K)
    if w == O: 
        return 1
    else: 
        return 0 # for X winning/drawing 

def step_O_then_random_X(board, player_to_move, action, rng=None):
    """
      - we pick an action
      - check if it's terminal -> stop
      - else opponent (X) plays uniformly random
    """
    # maybe modify rng later 
    if rng is None:
        rng = random.Random()

    if player_to_move != O:
        raise ValueError("This step function expects it's O to move.")

    board, player_to_move = apply_action(board, player_to_move, action)
    
    # check if someone's won 
    if terminal_state(board):
        return board, player_to_move

    # opponent plays a random move from the legal actions 
    actions = legal_actions(board)
    # no legal actions == draw 
    if actions:  
        a_opp = rng.choice(actions)
        board, player_to_move = apply_action(board, player_to_move, a_opp)
        
    return board, player_to_move