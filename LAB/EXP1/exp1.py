
import csv

def find_s(filename):
    with open(filename, 'r') as file:
        data = list(csv.reader(file))

    headers = data[0][:-1]
    examples = data[1:]

    hypothesis = None

    for row in examples:
        if row[-1].lower() == 'yes':
            if hypothesis is None:
                hypothesis = row[:-1]
            else:
                for i in range(len(hypothesis)):
                    if hypothesis[i] != row[i]:
                        hypothesis[i] = '?'

    print("Final Hypothesis:")
    print(dict(zip(headers, hypothesis)))

find_s("training.csv")
