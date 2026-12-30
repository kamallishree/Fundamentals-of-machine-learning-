
import pandas as pd
import math
from collections import Counter

# Create dataset
data = {
    'Outlook': ['Sunny','Sunny','Overcast','Rain','Rain',
                'Rain','Overcast','Sunny','Sunny','Rain',
                'Sunny','Overcast','Overcast','Rain'],

    'Temperature': ['Hot','Hot','Hot','Mild','Cool','Cool',
                    'Cool','Mild','Cool','Mild','Mild','Mild',
                    'Hot','Mild'],

    'Humidity': ['High','High','High','High','Normal','Normal',
                 'Normal','High','Normal','Normal','Normal',
                 'High','Normal','High'],

    'Wind': ['Weak','Strong','Weak','Weak','Weak','Strong',
             'Strong','Weak','Weak','Weak','Strong','Strong',
             'Weak','Strong'],

    'PlayTennis': ['No','No','Yes','Yes','Yes','No','Yes',
                   'No','Yes','Yes','Yes','Yes','Yes','No']
}

df = pd.DataFrame(data)

# Calculate entropy
def entropy(target):
    counts = Counter(target)
    total = len(target)

    return -sum(
        (count/total) * math.log2(count/total)
        for count in counts.values()
    )

# Calculate information gain
def information_gain(df, attribute, target):
    total_entropy = entropy(df[target])
    values = df[attribute].unique()

    weighted_entropy = 0

    for value in values:
        subset = df[df[attribute] == value]
        weighted_entropy += (
            len(subset) / len(df)
        ) * entropy(subset[target])

    return total_entropy - weighted_entropy

# Build ID3 decision tree
def id3(df, attributes, target):

    # If all examples have same class
    if len(df[target].unique()) == 1:
        return df[target].iloc[0]

    # If no attributes remain
    if not attributes:
        return df[target].mode()[0]

    # Select attribute with maximum information gain
    best_attribute = max(
        attributes,
        key=lambda attr: information_gain(df, attr, target)
    )

    tree = {best_attribute: {}}

    for value in df[best_attribute].unique():
        subset = df[df[best_attribute] == value]

        if subset.empty:
            tree[best_attribute][value] = df[target].mode()[0]
        else:
            remaining = [
                attr for attr in attributes
                if attr != best_attribute
            ]

            tree[best_attribute][value] = id3(
                subset, remaining, target
            )

    return tree

# Classify a new sample
def predict(tree, sample):
    if not isinstance(tree, dict):
        return tree

    attribute = next(iter(tree))
    value = sample[attribute]

    if value not in tree[attribute]:
        return "Unknown"

    return predict(tree[attribute][value], sample)

# Display information gain
attributes = ['Outlook', 'Temperature', 'Humidity', 'Wind']

print("Information Gain:")
for attr in attributes:
    print(attr, ":", round(
        information_gain(df, attr, 'PlayTennis'), 4
    ))

# Construct decision tree
decision_tree = id3(df, attributes, 'PlayTennis')

print("\nConstructed Decision Tree:")
print(decision_tree)

# New sample
new_sample = {
    'Outlook': 'Sunny',
    'Temperature': 'Cool',
    'Humidity': 'High',
    'Wind': 'Strong'
}

# Prediction
result = predict(decision_tree, new_sample)

print("\nNew Sample:", new_sample)
print("Predicted Result:", result)
