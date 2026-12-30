import math

def cosine_similarity(
    vector_a: list[float],
    vector_b: list[float]
) -> float:

    if len(vector_a) != len(vector_b):
        raise ValueError("Vectors must have equal dimensions")

    mag_a = math.sqrt(
        sum(value ** 2 for value in vector_a)
    )

    mag_b = math.sqrt(
        sum(value ** 2 for value in vector_b)
    )

    if mag_a == 0 or mag_b == 0:
        raise ValueError("Cannot calculate similarity of zero vector")

    total = 0.0

    for i in range(len(vector_a)):
        total += vector_a[i] * vector_b[i]

    return total / (mag_a * mag_b)