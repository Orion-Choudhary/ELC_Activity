# Live deployment evaluation

- Streamlit accepts typed messages or replays held-out rows through the shared text cleaner and cached TF-IDF logistic regression pipeline.
- Across the first 33 logged predictions (3 typed, 30 replayed), preprocessing plus inference took a median of 2.48 ms and a mean of 3.49 ms.
- The minimum was 1.62 ms, the 95th percentile was 3.80 ms and the maximum was 36.51 ms on the first input.
- The stream sustained 3.87 events/s across 29 timestamp intervals. Its 100 ms pauses and Streamlit chart updates added delay beyond model time.
- Repeating the same happy message twice gave joy at 91.56% both times. This checks repeatability for one input only.
- A factual meeting time received sadness at 27.52%. The missing neutral class motivated a warning below 50% confidence.
- Four anger or fear predictions in the last ten events exceeded the 20% threshold and triggered the alert.
- Using the same cleaner during training and deployment kept all five reference labels and 30 probabilities consistent within 0.000001.
