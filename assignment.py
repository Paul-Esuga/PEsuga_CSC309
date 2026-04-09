# ==========================
# Drone Delivery Navigation
# ==========================

import heapq
from collections import deque

# --------- Graph Definition ---------
graph = {
    'A': {'B': 2, 'C': 5, 'D': 1},
    'B': {'A': 2, 'D': 2, 'E': 3},
    'C': {'A': 5, 'D': 2, 'F': 3},
    'D': {'A': 1, 'B': 2, 'C': 2, 'E': 1, 'F': 4},
    'E': {'B': 3, 'D': 1, 'G': 2},
    'F': {'C': 3, 'D': 4, 'G': 1},
    'G': {'E': 2, 'F': 1, 'H': 3},
    'H': {'G': 3}
}

heuristic = {
    'A': 7,
    'B': 6,
    'C': 6,
    'D': 4,
    'E': 2,
    'F': 2,
    'G': 1,
    'H': 0
}

start = 'A'
goal = 'H'

# ===================================
# Depth-First Search (DFS)
# ===================================
def dfs(graph, start, goal):
    visited = set()
    expanded = 0

    def dfs_helper(node, path):
        nonlocal expanded
        visited.add(node)
        expanded += 1

        if node == goal:
            return path

        for neighbor in graph[node]:
            if neighbor not in visited:
                result = dfs_helper(neighbor, path + [neighbor])
                if result:
                    return result
        return None

    path = dfs_helper(start, [start])
    return path, len(path) - 1 if path else None, expanded


# ===================================
# Breadth-First Search (BFS)
# ===================================
def bfs(graph, start, goal):
    visited = {start}
    queue = deque()
    queue.append((start, [start]))
    expanded = 0

    while queue:
        node, path = queue.popleft()
        expanded += 1

        if node == goal:
            return path, len(path) - 1, expanded

        for neighbor in graph[node]:
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, path + [neighbor]))

    return None, None, expanded


# ===================================
# Uniform Cost Search (UCS)
# ===================================
def ucs(graph, start, goal):
    frontier = []
    heapq.heappush(frontier, (0, start, [start]))
    best_cost = {start: 0}
    expanded = 0

    while frontier:
        cost, node, path = heapq.heappop(frontier)

        if cost > best_cost.get(node, float('inf')):
            continue

        expanded += 1

        if node == goal:
            return path, cost, expanded

        for neighbor, edge_cost in graph[node].items():
            new_cost = cost + edge_cost

            if new_cost < best_cost.get(neighbor, float('inf')):
                best_cost[neighbor] = new_cost
                heapq.heappush(frontier, (new_cost, neighbor, path + [neighbor]))

    return None, None, expanded


# ===================================
# A* Search
# ===================================
def a_star(graph, start, goal, heuristic):
    frontier = []
    heapq.heappush(frontier, (heuristic[start], 0, start, [start]))
    best_cost = {start: 0}
    expanded = 0

    while frontier:
        f_cost, g_cost, node, path = heapq.heappop(frontier)

        if g_cost > best_cost.get(node, float('inf')):
            continue

        expanded += 1

        if node == goal:
            return path, g_cost, expanded

        for neighbor, edge_cost in graph[node].items():
            new_g_cost = g_cost + edge_cost

            if new_g_cost < best_cost.get(neighbor, float('inf')):
                best_cost[neighbor] = new_g_cost
                new_f_cost = new_g_cost + heuristic[neighbor]
                heapq.heappush(frontier, (new_f_cost, new_g_cost, neighbor, path + [neighbor]))

    return None, None, expanded


# ===================================
# Optional: Battery-Constrained UCS
# ===================================
def ucs_with_battery(graph, start, goal, max_battery):
    frontier = []
    heapq.heappush(frontier, (0, start, [start]))
    best_cost = {start: 0}
    expanded = 0

    while frontier:
        cost, node, path = heapq.heappop(frontier)

        if cost > max_battery:
            continue

        if cost > best_cost.get(node, float('inf')):
            continue

        expanded += 1

        if node == goal:
            return path, cost, expanded

        for neighbor, edge_cost in graph[node].items():
            new_cost = cost + edge_cost

            if new_cost <= max_battery and new_cost < best_cost.get(neighbor, float('inf')):
                best_cost[neighbor] = new_cost
                heapq.heappush(frontier, (new_cost, neighbor, path + [neighbor]))

    return None, None, expanded


# ===================================
# Run and Compare
# ===================================
if __name__ == "__main__":
    dfs_path, dfs_steps, dfs_expanded = dfs(graph, start, goal)
    bfs_path, bfs_steps, bfs_expanded = bfs(graph, start, goal)
    ucs_path, ucs_cost, ucs_expanded = ucs(graph, start, goal)
    astar_path, astar_cost, astar_expanded = a_star(graph, start, goal, heuristic)

    print("DFS Path:", dfs_path)
    print("DFS Steps:", dfs_steps)
    print("DFS Nodes Expanded:", dfs_expanded)
    print()

    print("BFS Path:", bfs_path)
    print("BFS Steps:", bfs_steps)
    print("BFS Nodes Expanded:", bfs_expanded)
    print()

    print("UCS Path:", ucs_path)
    print("UCS Total Cost:", ucs_cost)
    print("UCS Nodes Expanded:", ucs_expanded)
    print()

    print("A* Path:", astar_path)
    print("A* Total Cost:", astar_cost)
    print("A* Nodes Expanded:", astar_expanded)
    print()

    # Optional battery constraint example
    battery_limit = 7
    battery_path, battery_cost, battery_expanded = ucs_with_battery(graph, start, goal, battery_limit)
    print("Battery-Constrained UCS Path:", battery_path)
    print("Battery-Constrained UCS Cost:", battery_cost)
    print("Battery-Constrained UCS Nodes Expanded:", battery_expanded)
