"""
MazeEnv: customizable grid maze compatible with CliffWalkingEnv interface.

Layout characters:
    '#'  wall — impassable; agent bounces back, reward = -1
    'S'  start state
    'G'  goal state (terminal, reward = 0)
    '.'  free cell (reward = -1 per step)
    'T'  trap (terminal, reward = -100)

Actions: 0=up, 1=down, 2=left, 3=right  (same as CliffWalkingEnv)

The plotter in scripts/ex1_plot.py uses:
    env.nrow, env.ncol, env.n_states, env.n_actions
    env.P[s][a] = [(prob, next_state, reward, done)]
    env.cliff_states  → cells rendered black (walls + traps)
    env.start_state, env.goal_state
    env.state_to_pos(s), env.pos_to_state(row, col)
    env.action_meaning
"""


class MazeEnv:
    def __init__(self, layout: list[str], slip_chance: float = 0.0):
        self.layout = layout
        self.slip_chance = slip_chance
        self.nrow = len(layout)
        self.ncol = max(len(row) for row in layout)
        self.n_states = self.nrow * self.ncol
        self.n_actions = 4
        self.action_meaning = ["^", "v", "<", ">"]

        self.wall_states: set[int] = set()
        self.trap_states: set[int] = set()
        self.start_state: int = 0
        self.goal_state: int = self.n_states - 1

        for r, row in enumerate(layout):
            for c, ch in enumerate(row):
                s = r * self.ncol + c
                if ch == "#":
                    self.wall_states.add(s)
                elif ch == "T":
                    self.trap_states.add(s)
                elif ch == "S":
                    self.start_state = s
                elif ch == "G":
                    self.goal_state = s

        # cliff_states is what the plotter renders as solid black cells
        self.cliff_states = list(self.wall_states | self.trap_states)

        self.P = self._build_transition_model()

    def _build_transition_model(self):
        # (dx, dy): dx = column delta, dy = row delta — same convention as CliffWalkingEnv
        moves = [(0, -1), (0, 1), (-1, 0), (1, 0)]
        P = [[[] for _ in range(self.n_actions)] for _ in range(self.n_states)]

        for r in range(self.nrow):
            for c in range(self.ncol):
                s = r * self.ncol + c

                # Terminal or wall cells self-loop with no further effect
                if s in self.wall_states or s in self.trap_states or s == self.goal_state:
                    for a in range(self.n_actions):
                        P[s][a] = [(1.0, s, 0.0, True)]
                    continue

                for a in range(self.n_actions):
                    for exec_a in range(self.n_actions):
                        dx, dy = moves[exec_a]
                        nr = min(self.nrow - 1, max(0, r + dy))
                        nc = min(self.ncol - 1, max(0, c + dx))
                        ns = nr * self.ncol + nc

                        # Hitting a wall bounces the agent back to s
                        if ns in self.wall_states:
                            ns = s

                        if ns in self.trap_states:
                            reward, done = -100.0, True
                        elif ns == self.goal_state:
                            reward, done = 0.0, True
                        else:
                            reward, done = -1.0, False

                        prob = (1.0 - self.slip_chance) if exec_a == a else self.slip_chance / (self.n_actions - 1)
                        P[s][a].append((prob, ns, reward, done))

        return P

    def state_to_pos(self, state: int):
        return state // self.ncol, state % self.ncol

    def pos_to_state(self, row: int, col: int):
        return row * self.ncol + col


# ---------------------------------------------------------------------------
# Predefined challenging mazes
# ---------------------------------------------------------------------------

# 1. SNAKE — a long serpentine corridor. The agent has no shortcuts;
#    it must follow the winding path end-to-end.
SNAKE_MAZE = [
    "####################",
    "#S.................#",
    "##################.#",
    "#..................#",
    "#.##################",
    "#.................G#",
    "####################",
]

# 2. BOTTLENECK — three large open rooms joined by single-cell doorways.
#    The agent must find each doorway; random policies spend most time lost.
BOTTLENECK_MAZE = [
    "#####################",
    "#S....#.......#....G#",
    "#.....#.......#.....#",
    "#.....#.......#.....#",
    "#.....#.......#.....#",
    "######.########.#####",
    "#.....#.......#.....#",
    "#.....#.......#.....#",
    "#.....#.......#.....#",
    "#.....#.......#.....#",
    "#####################",
]

# 3. TRAP ISLAND — an open arena littered with patches of deadly traps.
#    The agent must thread through narrow safe corridors.
TRAP_ISLAND_MAZE = [
    "####################",
    "#S..................#",
    "#.TTTT..TTTT..TTTT.#",
    "#.T..T..T..T..T..T.#",
    "#.T..T..T..T..T..T.#",
    "#.TTTT..T..T..TTTT.#",
    "#.......T..T.......#",
    "#.......TTTT.......#",
    "#..................G#",
    "####################",
]

# 4. LABYRINTH — a proper branching maze with many dead ends.
#    The optimal path weaves through the full grid.
LABYRINTH_MAZE = [
    "#####################",
    "#S..#...........#...#",
    "#.#.#.#########.#.#.#",
    "#.#...#.....#...#.#.#",
    "#.#####.###.#.###.#.#",
    "#.......#.#...#...#.#",
    "#.#######.#####.###.#",
    "#.#.......#.....#...#",
    "#.#.#######.###.#.#.#",
    "#...#.......#.....#G#",
    "#####################",
]

# 5. GAUNTLET — wide start area funnelling into a long, branching corridor
#    full of dead ends and trap pits. Tests both exploration and precision.
GAUNTLET_MAZE = [
    "########################",
    "#S......................#",
    "#.######################",
    "#.#....................T#",
    "#.#.####################",
    "#.#.#T.................#",
    "#.#.#.##################",
    "#.#.#.#...............T#",
    "#.#.#.#.################",
    "#.#.#.#.#..............#",
    "#.#.#.#.#.##############",
    "#.#.#.#.#.#..........G.#",
    "#...#...#...############",
    "########################",
]

MAZES = {
    "snake": SNAKE_MAZE,
    "bottleneck": BOTTLENECK_MAZE,
    "trap_island": TRAP_ISLAND_MAZE,
    "labyrinth": LABYRINTH_MAZE,
    "gauntlet": GAUNTLET_MAZE,
}
