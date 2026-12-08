# Fuzzy sets: each element maps to a membership value between 0 and 1
A = {'x1': 0.2, 'x2': 0.5, 'x3': 0.8, 'x4': 1.0}
B = {'x1': 0.6, 'x2': 0.3, 'x3': 0.7, 'x4': 0.4}

def union(A, B):
    return {x: max(A[x], B[x]) for x in A}

def intersection(A, B):
    return {x: min(A[x], B[x]) for x in A}

def complement(A):
    return {x: round(1 - A[x], 2) for x in A}

def algebraic_sum(A, B):
    return {x: round(A[x] + B[x] - A[x] * B[x], 2) for x in A}

def algebraic_product(A, B):
    return {x: round(A[x] * B[x], 2) for x in A}

def core(A):
    return [x for x in A if A[x] == 1]

def height(A):
    return max(A.values())

print("A =", A)
print("B =", B)
print("Union             :", union(A, B))
print("Intersection      :", intersection(A, B))
print("Complement of A   :", complement(A))
print("Complement of B   :", complement(B))
print("Algebraic Sum     :", algebraic_sum(A, B))
print("Algebraic Product :", algebraic_product(A, B))
print("Core of A         :", core(A))
print("Height of A       :", height(A))
print("Height of B       :", height(B))