
import csv

def covers(h, x):
    return all(a == '?' or a == b for a, b in zip(h, x))

def more_general(h1, h2):
    return all(a == '?' or a == b for a, b in zip(h1, h2))

def candidate_elimination(filename):
    with open(filename, 'r') as file:
        data = list(csv.reader(file))

    attributes = data[0][:-1]
    examples = data[1:]

    domains = [
        set(row[i] for row in examples)
        for i in range(len(attributes))
    ]

    S = None
    G = {tuple(['?'] * len(attributes))}

    for row in examples:
        x = row[:-1]
        label = row[-1].lower()

        if label == 'yes':
            if S is None:
                S = tuple(x)
            else:
                S = tuple(
                    S[i] if S[i] == x[i] else '?'
                    for i in range(len(attributes))
                )

            G = {g for g in G if covers(g, x)}

        else:
            new_G = set()

            for g in G:
                if covers(g, x):
                    for i in range(len(attributes)):
                        if g[i] == '?':
                            for value in domains[i]:
                                if value != x[i]:
                                    h = list(g)
                                    h[i] = value
                                    h = tuple(h)

                                    if S is None or more_general(h, S):
                                        new_G.add(h)
                else:
                    new_G.add(g)

            G = new_G

            # Remove redundant general hypotheses
            G = {
                g for g in G
                if not any(
                    g != other and more_general(other, g)
                    for other in G
                )
            }

    print("Specific Boundary (S):")
    print(S)

    print("\nGeneral Boundary (G):")
    for g in G:
        print(g)

candidate_elimination("training.csv")
