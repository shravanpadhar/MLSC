import random
import math

# ---------------- Settings ----------------
POP_SIZE = 50          # how many solutions in the population
GENERATIONS = 100      # how many rounds of evolution
CROSSOVER_RATE = 0.8   # chance that two parents mix
MUTATION_RATE = 0.1    # chance that a child is changed randomly
X_MIN, X_MAX = -1, 2   # search range


# ---------------- The function we want to minimize ----------------
def objective(x):
    return x * math.sin(10 * math.pi * x) + 2


# ---------------- 1. Initialization ----------------
def initialize_population():
    # Pick POP_SIZE random numbers between X_MIN and X_MAX
    return [random.uniform(X_MIN, X_MAX) for _ in range(POP_SIZE)]


# ---------------- 2. Fitness ----------------
def fitness(x):
    # We want the SMALLEST objective value, GA likes BIGGER fitness.
    # So we flip the sign: smaller objective -> bigger fitness.
    return -objective(x)


# ---------------- 3. Selection (tournament) ----------------
def selection(population, size=3):
    # Pick 3 random individuals and return the best one
    contestants = random.sample(population, size)
    return max(contestants, key=fitness)


# ---------------- 4. Crossover ----------------
def crossover(p1, p2):
    if random.random() < CROSSOVER_RATE:
        # Children are random points around/between the two parents
        low, high = min(p1, p2), max(p1, p2)
        gap = high - low
        child1 = random.uniform(low - 0.5 * gap, high + 0.5 * gap)
        child2 = random.uniform(low - 0.5 * gap, high + 0.5 * gap)
        return child1, child2
    return p1, p2   # no crossover: children are copies of parents


# ---------------- 5. Mutation ----------------
def mutate(x):
    if random.random() < MUTATION_RATE:
        x += random.gauss(0, 0.1)   # add a small random change
    # keep x inside the allowed range
    return max(X_MIN, min(X_MAX, x))


# ---------------- 6. Replacement ----------------
def replacement(population):
    # Build a whole new generation; old population is thrown away.
    best = max(population, key=fitness)
    new_population = [best]          # elitism: keep the best one safe

    while len(new_population) < POP_SIZE:
        p1 = selection(population)
        p2 = selection(population)
        c1, c2 = crossover(p1, p2)
        new_population.append(mutate(c1))
        if len(new_population) < POP_SIZE:
            new_population.append(mutate(c2))
    return new_population


# ---------------- Main GA loop ----------------
def genetic_algorithm():
    population = initialize_population()

    for gen in range(GENERATIONS):
        population = replacement(population)
        best = max(population, key=fitness)
        if gen % 10 == 0 or gen == GENERATIONS - 1:
            print(f"Generation {gen:3d} | best x = {best:.5f} | f(x) = {objective(best):.5f}")

    return max(population, key=fitness)


if __name__ == "__main__":
    best_x = genetic_algorithm()
    print("\nBest solution found")
    print(f"x    = {best_x:.5f}")
    print(f"f(x) = {objective(best_x):.5f}")
