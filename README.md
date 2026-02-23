# numpy_scores.py

import numpy as np
np.random.seed(42)
scores = np.random.randint(50, 101, size=(5, 4))
print("Scores: \n", scores)
print("\n 3rd student, 2nd subject: ", scores[2, 1])
print("\n Last 2 student: \n", scores[-2:, :])
print("\n First 3 student(subjects 2 & 3): ", scores[:3, 1:3])


col_mean=np.round(np.mean(scores, axis=0), 2)
print("\n columns-Wise Mean: ", col_mean)

curve = np.array([5, 3, 7, 2])
curved_scores = scores + curve

curved_scores = np.clip(curved_scores, None, 100)
print("\n curved scores: \n", curved_scores)

row_max = np.max(curved_scores, axis=1)
print("\n Row_wise max (Best score per Student): ", row_max)

row_min = np.min(curved_scores, axis=1, keepdims=True)
row_max = np.max(curved_scores, axis=1, keepdims=True)

normalized = (curved_scores-row_min)/(row_max - row_min)
print("\n Normalized scores: \n", normalized)
max_index = np.unravel_index(np.argmax(normalized), normalized.shape)
print("\n Highest Normalized value at (student, subject): ", max_index)
above_90 = curved_scores[curved_scores > 90]
print("\n Scores above 90: ", above_90)
