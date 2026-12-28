# Model behavior

## 1. Unexpected inputs

- Neutral — “The meeting starts at 4 PM.” → sadness (34.8%).
- Sarcasm — “Oh wonderful, another power cut just before my deadline.” → joy (93.0%).
- Technical — “NullPointerException at line 42.” → joy (60.6%).
- Mixed — “I am excited to graduate but sad to leave my friends.” → sadness (58.2%).

The classifier must select one of six emotions even for facts and error logs. TF-IDF weights words and adjacent pairs, so a positive cue like “wonderful” can outweigh sarcastic intent. A single winning label also hides competing feelings in the graduation example.

## 2. Teammate messages

The model matched 2/8 intended emotions (25.0%) versus 89.85% on the held-out test set (-64.85 percentage points). 3 of 8 predictions fell below the dashboard’s 50% confidence threshold.

| Author | Intended | Predicted | Confidence | Strongest positive feature |
|---|---|---|---:|---|
| Utkarsh | joy | joy | 51.43% | breakfast |
| Utkarsh | sadness | joy | 47.09% | number |
| Prerna | anger | joy | 60.47% | read |
| Prerna | fear | sadness | 78.33% | alone |
| Abhinav | love | sadness | 34.25% | heart |
| Abhinav | surprise | sadness | 44.08% | used |
| Rohin | sadness | sadness | 82.45% | alone |
| Rohin | love | joy | 65.73% | piece |

TF-IDF assigns weights to individual words and adjacent pairs. The strongest feature shows one contribution to the predicted class score. The model can miss emotions implied by the whole situation, especially when the writer never names the feeling. Each message changes the observed accuracy by 12.5 percentage points, so the gap is descriptive only.

In Prerna’s example, persistent knocking while home alone implies fear. The model chose sadness instead.

## 3. One change at a time

Shifts compare the highest probability before and after each edit, even if the winning class changes.

- Caps — 0/6 label changes, +0.00 percentage points on average. Lowercasing restores the same tokens.
- Emoji — 0/6 label changes, +0.00 percentage points on average. The cleaner removes emoji.
- Negation — 0/6 label changes, -0.38 percentage points on average. The cleaner keeps ‘not’, but phrase weights need not reverse polarity.
- Punctuation — 0/6 label changes, +0.00 percentage points on average. The cleaner strips exclamation marks.
- Slang — 0/6 label changes, +0.00 percentage points on average. An extra word matters only if it activates learned features.
- Typo — 5/6 label changes, -47.68 percentage points on average. Misspellings can remove familiar words and their adjacent pairs.
